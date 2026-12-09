import re
import uuid
from time import perf_counter
from qdrant_client import QdrantClient, models
from app.config import settings
from app.chunking import chunk_text, estimate_tokens
from app.providers import embed_texts, rerank, generate_grounded_answer


class RAGService:
    def __init__(self):
        if not settings.qdrant_url or not settings.qdrant_api_key:
            raise RuntimeError("QDRANT_URL and QDRANT_API_KEY must be configured.")
        self.client = QdrantClient(url=settings.qdrant_url, api_key=settings.qdrant_api_key, timeout=30)
        self._ensure_collection()

    def _ensure_collection(self):
        if not self.client.collection_exists(settings.collection):
            self.client.create_collection(
                collection_name=settings.collection,
                vectors_config=models.VectorParams(size=settings.dimension, distance=models.Distance.COSINE),
            )

    def ingest(self, text: str, title: str, source: str) -> dict:
        chunks = chunk_text(text, settings.chunk_size, settings.chunk_overlap)
        if not chunks:
            raise ValueError("The supplied document contains no extractable text.")
        identity = f"mini-rag:{source.strip()}\0{title.strip()}\0{text}"
        doc_id = str(uuid.uuid5(uuid.NAMESPACE_URL, identity))
        vectors = embed_texts([c["text"] for c in chunks], "RETRIEVAL_DOCUMENT")
        if len(vectors) != len(chunks):
            raise RuntimeError("The embedding provider returned an incomplete vector set.")
        if any(len(vector) != settings.dimension for vector in vectors):
            raise RuntimeError("The embedding provider returned vectors with an unexpected dimension.")
        points = []
        for index, (chunk, vector) in enumerate(zip(chunks, vectors)):
            points.append(models.PointStruct(
                id=str(uuid.uuid5(uuid.UUID(doc_id), str(index))),
                vector=vector,
                payload={
                    "doc_id": doc_id,
                    "source": source,
                    "title": title,
                    "section": "Document body",
                    "position": chunk["token_start"],
                    "token_end": chunk["token_end"],
                    "chunk_index": index,
                    "text": chunk["text"],
                },
            ))
        self.client.upsert(collection_name=settings.collection, points=points, wait=True)
        return {"document_id": doc_id, "title": title, "source": source, "chunks_indexed": len(points),
                "tokens_estimated": estimate_tokens(text)}

    def query(self, question: str) -> dict:
        question = question.strip()
        if not question:
            raise ValueError("Question must not be empty.")
        started = perf_counter()
        q_vector = embed_texts([question], "RETRIEVAL_QUERY")[0]
        embedded_at = perf_counter()
        search = self.client.query_points(
            collection_name=settings.collection,
            query=q_vector,
            limit=settings.retrieval_top_k,
            with_payload=True,
        )
        retrieved_at = perf_counter()
        candidates = [p.payload for p in search.points if p.payload and p.payload.get("text")]
        if not candidates:
            return {"answer": "I couldn't find relevant information in the indexed documents.",
                    "sources": [], "metrics": {"total_ms": round((perf_counter()-started)*1000, 2),
                    "retrieval_count": 0, "reranked_count": 0, "estimated_input_tokens": estimate_tokens(question),
                    "estimated_output_tokens": 0, "estimated_cost_usd": 0.0}}
        ranked = rerank(question, [c["text"] for c in candidates], settings.rerank_top_n)
        reranked_at = perf_counter()
        selected = []
        for result in ranked:
            if not 0 <= result["index"] < len(candidates):
                raise RuntimeError("The reranker returned an invalid candidate index.")
            item = dict(candidates[result["index"]])
            item["rerank_score"] = result["score"]
            selected.append(item)
        answer, prompt_tokens, completion_tokens = generate_grounded_answer(question, selected)
        if any(
            int(citation) < 1 or int(citation) > len(selected)
            for citation in re.findall(r"\[(\d+)\]", answer)
        ):
            raise RuntimeError("Gemini returned a citation that does not match the supplied sources.")
        finished = perf_counter()
        # If the model returns no answer, citations remain tied to the retrieved source snippets.
        sources = [{"citation": i, "source": item.get("source"), "title": item.get("title"),
                    "chunk_index": item.get("chunk_index"), "position": item.get("position"),
                    "text": item.get("text"), "rerank_score": round(item.get("rerank_score", 0), 4)}
                   for i, item in enumerate(selected, start=1)]
        embedding_tokens = estimate_tokens(question)
        estimated_cost = (
            (prompt_tokens * settings.input_cost + completion_tokens * settings.output_cost
             + embedding_tokens * settings.embedding_cost) / 1_000_000
        )
        return {"answer": answer, "sources": sources, "metrics": {
            "total_ms": round((finished-started)*1000, 2),
            "embedding_ms": round((embedded_at-started)*1000, 2),
            "retrieval_ms": round((retrieved_at-embedded_at)*1000, 2),
            "rerank_ms": round((reranked_at-retrieved_at)*1000, 2),
            "generation_ms": round((finished-reranked_at)*1000, 2),
            "retrieval_count": len(candidates), "reranked_count": len(selected),
            "estimated_input_tokens": prompt_tokens or estimate_tokens(question + " " + " ".join(x['text'] for x in selected)),
            "estimated_output_tokens": completion_tokens or estimate_tokens(answer),
            "estimated_cost_usd": round(estimated_cost, 8),
        }}
