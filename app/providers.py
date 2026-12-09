from google import genai
from google.genai import types
import cohere
from app.config import settings


class ProviderConfigurationError(RuntimeError):
    pass


def _gemini_client():
    if not settings.gemini_api_key:
        raise ProviderConfigurationError("GEMINI_API_KEY is missing. Add it to your environment.")
    return genai.Client(api_key=settings.gemini_api_key)


def _cohere_client():
    if not settings.cohere_api_key:
        raise ProviderConfigurationError("COHERE_API_KEY is missing. Add it to your environment.")
    return cohere.ClientV2(api_key=settings.cohere_api_key)


def embed_texts(texts: list[str], task_type: str) -> list[list[float]]:
    if not texts:
        return []
    client = _gemini_client()
    # Keep requests bounded; the assessment corpus is intentionally small.
    vectors: list[list[float]] = []
    for text in texts:
        response = client.models.embed_content(
            model=settings.embedding_model,
            contents=text,
            config=types.EmbedContentConfig(
                task_type=task_type,
                output_dimensionality=settings.dimension,
            ),
        )
        vectors.append(response.embeddings[0].values)
    return vectors


def rerank(query: str, documents: list[str], top_n: int) -> list[dict]:
    if not documents:
        return []
    response = _cohere_client().rerank(
        model=settings.rerank_model,
        query=query,
        documents=documents,
        top_n=min(top_n, len(documents)),
    )
    return [
        {"index": item.index, "score": float(item.relevance_score)}
        for item in response.results
    ]


def generate_grounded_answer(query: str, contexts: list[dict]) -> tuple[str, int, int]:
    client = _gemini_client()
    numbered = []
    for index, item in enumerate(contexts, start=1):
        numbered.append(
            f"[{index}] Source: {item.get('source', 'unknown')} | "
            f"Title: {item.get('title', 'Untitled')} | Chunk: {item.get('chunk_index', '?')}\n"
            f"{item['text']}"
        )
    context_block = "\n\n---\n\n".join(numbered)
    prompt = f"""You are a careful retrieval-grounded assistant. Answer the user's question using ONLY the supplied context.

Rules:
- Cite every factual claim using the provided citation labels exactly, e.g. [1] or [2].
- Do not invent facts, citations, sources, or details absent from the context.
- If the context does not contain enough evidence, say: "I couldn't find enough information in the provided documents to answer that reliably."
- Be concise, direct, and distinguish conflicting evidence if any.

CONTEXT:
{context_block}

QUESTION:
{query}

ANSWER:"""
    response = client.models.generate_content(
        model=settings.chat_model,
        contents=prompt,
        config=types.GenerateContentConfig(temperature=0.1),
    )
    answer = (response.text or "").strip()
    if not answer:
        raise RuntimeError("Gemini returned an empty answer.")
    usage = getattr(response, "usage_metadata", None)
    input_tokens = int(getattr(usage, "prompt_token_count", 0) or 0)
    output_tokens = int(getattr(usage, "candidates_token_count", 0) or 0)
    return answer, input_tokens, output_tokens
