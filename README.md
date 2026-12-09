# Mini RAG — Document Intelligence

A small, deployable retrieval-augmented generation application. Users paste text or upload a TXT, Markdown, CSV, JSON, PDF, or DOCX file, then ask questions answered from retrieved and reranked passages with inline citations.

## Architecture

```mermaid
flowchart TD
  UI[Browser UI: HTML / CSS / JS] --> API[FastAPI]
  API --> ING[Ingestion: extract + chunk]
  ING --> EMB[Gemini Embeddings]
  EMB --> DB[(Qdrant Cloud)]
  API --> Q[Question]
  Q --> QE[Gemini Query Embedding]
  QE --> RET[Qdrant top-k retrieval]
  RET --> RR[Cohere Rerank]
  RR --> GEN[Gemini grounded generation]
  GEN --> OUT[Answer + citations + source snippets + metrics]
  OUT --> UI
```

## Stack

- Python 3.11, FastAPI
- Qdrant Cloud vector database
- Gemini Embeddings (`gemini-embedding-001`), 768 dimensions
- Cohere Rerank (`rerank-v3.5`)
- Gemini chat model (configurable; default `gemini-3.5-flash-lite`)
- Plain HTML/CSS/JavaScript frontend
- Render Docker web service

## Index and ingestion configuration

| Setting | Default |
|---|---:|
| Collection | `mini_rag_documents` |
| Distance | Cosine |
| Vector dimension | 768 |
| Chunk size | 1,000 tokens |
| Overlap | 120 tokens |
| Chunk metadata | `doc_id`, `source`, `title`, `section`, `position`, `token_end`, `chunk_index`, `text` |
| Upsert strategy | Stable document UUID from source, title and content; stable point UUID per document + chunk index; Qdrant `upsert` |

The chunker uses `tiktoken`'s `cl100k_base` encoding as a practical token-count approximation. Offsets are token positions within the extracted document. The current version treats each ingested source as one section (`Document body`).

## Retrieval and reranking

1. Embed the user query with Gemini using `RETRIEVAL_QUERY` task type.
2. Retrieve up to 10 nearest vectors from Qdrant using cosine similarity.
3. Send candidate chunk text to Cohere Rerank and retain the top 4.
4. Pass only the reranked chunks to Gemini for grounded generation.
5. Number the retained passages and request inline citations (`[1]`, `[2]`). Display the exact supporting snippets below the answer.

The implementation uses vector top-k retrieval followed by a dedicated cross-encoder reranking API. It does not currently implement MMR. Reranking is the second-stage relevance filter.

## Quick start

### 1. Create provider resources

- Create a Qdrant Cloud free cluster and copy its HTTPS URL and API key.
- Create a Gemini API key in Google AI Studio.
- Create a Cohere trial API key for assessment testing. Trial keys are rate limited and are not intended for production/commercial use.

### 2. Configure environment

On Windows, create and activate a Python 3.11 virtual environment, install dependencies, and copy the environment template:

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -r requirements.txt
Copy-Item .env.example .env
```

On macOS or Linux:

```bash
python3.11 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
cp .env.example .env
```

Edit `.env` and set `GEMINI_API_KEY`, `COHERE_API_KEY`, `QDRANT_URL`, and `QDRANT_API_KEY`. Optional model, collection, chunking, retrieval, and cost settings are listed in `.env.example`. The default chat model was verified with the configured Gemini account during the latest local integration check; provider model availability can change.

If `.env` already exists, update it instead of copying over it so existing credentials are preserved.

### 3. Run locally

```bash
uvicorn app.main:app --reload
```

Open <http://127.0.0.1:8000>. Health check: <http://127.0.0.1:8000/health>.

### 4. Run tests

```bash
pytest -q
```

The automated tests cover chunk overlap, document extraction and upload handling, whitespace-only queries, and idempotent upserts. They do not require live provider credentials.

## Deployment on Render

1. Push this repository to a public GitHub repository.
2. In Render, create a new Blueprint or Docker Web Service from the repository.
3. Add `GEMINI_API_KEY`, `COHERE_API_KEY`, `QDRANT_URL`, and `QDRANT_API_KEY` as secret environment variables.
4. Deploy and verify `/health`, document ingestion, retrieval, reranking, answer generation, and citations.

Render free instances spin down after inactivity, so the first request after idle may be slow. Qdrant free clusters may also suspend after extended inactivity. Treat this as an assessment/demo deployment, not a production SLA.

## Evaluation

`evaluation/gold_set.json` contains five question/answer cases grounded in `evaluation/demo_corpus.txt`, including one intentionally unanswerable question. To reproduce the evaluation:

1. Start the app and ingest `evaluation/demo_corpus.txt` through the UI.
2. Ask each question in `gold_set.json` through the UI.
3. For each answerable item, mark retrieval as a hit only if the expected evidence appears in the displayed reranked sources. Mark answer success only if the answer is correct and its citations map to those sources.
4. For the unanswerable item, mark abstention correct only if the app clearly says the documents do not contain enough information.
5. Record the observed counts before calculating the metrics below; do not treat these as pre-measured scores.

### Observed local smoke test (2026-12-09)

All five questions returned HTTP 200 in one live run. Manual review found:

| Result | Observed |
|---|---:|
| Answerable cases with expected evidence in the retrieved/reranked sources | 4/4 |
| Answerable cases answered correctly with citations mapped to displayed sources | 4/4 |
| Unanswerable cases correctly abstained | 1/1 |

These are results from a five-question smoke test, not a statistically meaningful benchmark. The run used a Qdrant collection that also contained an unrelated pre-existing document, so retrieval scores may be affected by that content. Re-run the evaluation against a fresh, dedicated collection before treating these numbers as final.

Suggested metrics:

- Retrieval hit rate@4 = questions where expected evidence appears in the four reranked chunks / total questions.
- Answer success rate = questions answered correctly with valid citations / total questions.
- Abstention accuracy = unanswerable questions where the system correctly declines to guess / unanswerable questions.

Do not report these metrics until you have run the five examples and recorded actual results.

## Security and limitations

- API keys are read only from server-side environment variables; never put them in frontend JavaScript or commit `.env`.
- Upload limit: 10 MB; extracted text limit: 2 MB.
- PDF extraction is text-based; scanned/image-only PDFs need OCR, which is not included.
- The initial implementation uses one Qdrant collection shared by this demo. It does not provide user authentication or per-user tenant isolation. Do not expose it to untrusted multi-user workloads without adding auth and access controls.
- Token and cost figures are rough estimates. Configure model prices in `.env`; defaults of zero represent an assumed free-tier/demo cost, not a guarantee that provider usage is free.
- Free-tier provider policies, quotas, and model availability can change. Check provider dashboards before deployment. Avoid sending confidential data to free-tier services unless their data-use terms are acceptable.

## Remarks / trade-offs

- FastAPI serves the UI and API from one process to keep deployment simple.
- Vector retrieval uses cosine top-k rather than MMR; Cohere reranking supplies a distinct second-stage relevance pass.
- Chunk token counts use `cl100k_base` as an approximation; production systems should evaluate chunking against the target embedding model and corpus.
- Current metadata section is a generic `Document body`; heading-aware section extraction is a possible improvement.
- The gold set contains five manual evaluation cases; record actual results before reporting metrics.
- Add auth, deletion/re-index endpoints, per-user filters, retries/backoff, structured logging, and automated retrieval evaluation for a production deployment.

## Submission checklist

- [ ] Public GitHub repository
- [ ] Working live URL; first screen loads
- [ ] Qdrant collection/index details documented
- [ ] Upload/paste ingestion works
- [ ] Query → retrieval → reranking → grounded answer works
- [ ] Inline citations map to visible source snippets
- [ ] Timing and token/cost estimates visible
- [ ] Five real Q/A evaluation examples and measured results
- [ ] `.env.example` present; no secrets committed
- [ ] Add your resume URL here: **Resume link: [add link]**
