import os
from dataclasses import dataclass
from dotenv import load_dotenv

load_dotenv()

@dataclass(frozen=True)
class Settings:
    gemini_api_key: str = os.getenv("GEMINI_API_KEY", "")
    cohere_api_key: str = os.getenv("COHERE_API_KEY", "")
    qdrant_url: str = os.getenv("QDRANT_URL", "")
    qdrant_api_key: str = os.getenv("QDRANT_API_KEY", "")
    embedding_model: str = os.getenv("GEMINI_EMBEDDING_MODEL", "gemini-embedding-001")
    chat_model: str = os.getenv("GEMINI_CHAT_MODEL", "gemini-3.5-flash-lite")
    rerank_model: str = os.getenv("COHERE_RERANK_MODEL", "rerank-v3.5")
    collection: str = os.getenv("QDRANT_COLLECTION", "mini_rag_documents")
    dimension: int = int(os.getenv("EMBEDDING_DIMENSION", "768"))
    chunk_size: int = int(os.getenv("CHUNK_SIZE_TOKENS", "1000"))
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP_TOKENS", "120"))
    retrieval_top_k: int = int(os.getenv("RETRIEVAL_TOP_K", "10"))
    rerank_top_n: int = int(os.getenv("RERANK_TOP_N", "4"))
    input_cost: float = float(os.getenv("GEMINI_INPUT_USD_PER_1M", "0"))
    output_cost: float = float(os.getenv("GEMINI_OUTPUT_USD_PER_1M", "0"))
    embedding_cost: float = float(os.getenv("GEMINI_EMBED_USD_PER_1M", "0"))

settings = Settings()
