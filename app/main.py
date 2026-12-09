from pathlib import Path
from time import perf_counter
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field
from pypdf import PdfReader
from pypdf.errors import PdfReadError
from docx import Document
from docx.opc.exceptions import PackageNotFoundError
from io import BytesIO
from zipfile import BadZipFile
from app.rag import RAGService
from app.providers import ProviderConfigurationError

BASE_DIR = Path(__file__).resolve().parent
app = FastAPI(title="Mini RAG", version="1.0.0", description="Document-grounded Q&A with retrieval, reranking and citations")
app.mount("/static", StaticFiles(directory=BASE_DIR / "static"), name="static")
_service = None
MAX_UPLOAD_BYTES = 10 * 1024 * 1024


def get_service():
    global _service
    if _service is None:
        _service = RAGService()
    return _service


class QueryRequest(BaseModel):
    question: str = Field(min_length=3, max_length=2000)


def extract_upload(filename: str, data: bytes) -> str:
    suffix = Path(filename).suffix.lower()
    if suffix in {".txt", ".md", ".csv", ".json"}:
        return data.decode("utf-8")
    if suffix == ".pdf":
        reader = PdfReader(BytesIO(data))
        return "\n".join(page.extract_text() or "" for page in reader.pages)
    if suffix == ".docx":
        doc = Document(BytesIO(data))
        return "\n".join(p.text for p in doc.paragraphs if p.text.strip())
    raise ValueError("Supported file types: .txt, .md, .csv, .json, .pdf, .docx")


@app.get("/")
def home():
    return FileResponse(BASE_DIR / "static" / "index.html")


@app.get("/health")
def health():
    return {"status": "ok", "service": "mini-rag"}


@app.post("/api/documents")
async def add_document(text: str = Form(default=""), title: str = Form(default="Pasted document"),
                       file: UploadFile | None = File(default=None)):
    started = perf_counter()
    try:
        source = "pasted-text"
        content = text.strip()
        if file and file.filename:
            raw = await file.read(MAX_UPLOAD_BYTES + 1)
            if len(raw) > MAX_UPLOAD_BYTES:
                raise HTTPException(status_code=413, detail="Maximum upload size is 10 MB.")
            try:
                content = extract_upload(file.filename, raw).strip()
            except (UnicodeDecodeError, PdfReadError, PackageNotFoundError, BadZipFile) as exc:
                raise HTTPException(status_code=400, detail="The uploaded file could not be read.") from exc
            title = title.strip() or Path(file.filename).stem
            source = file.filename
        if not content:
            raise HTTPException(status_code=400, detail="Paste text or choose a supported file.")
        if len(content) > 2_000_000:
            raise HTTPException(status_code=413, detail="Maximum extracted text size is 2 MB.")
        result = get_service().ingest(content, title.strip() or "Untitled document", source)
        result["ingestion_ms"] = round((perf_counter()-started)*1000, 2)
        return result
    except HTTPException:
        raise
    except (ValueError, ProviderConfigurationError, RuntimeError) as exc:
        raise HTTPException(status_code=400, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Ingestion failed: {exc}") from exc


@app.post("/api/query")
def ask(request: QueryRequest):
    try:
        question = request.question.strip()
        if not question:
            raise HTTPException(status_code=400, detail="Question must not be empty.")
        return get_service().query(question)
    except HTTPException:
        raise
    except (ProviderConfigurationError, RuntimeError) as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        raise HTTPException(status_code=502, detail=f"Query failed: {exc}") from exc
