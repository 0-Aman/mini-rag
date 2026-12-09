import tiktoken

# cl100k_base is a practical, deterministic approximation for chunk sizing.
_ENCODER = tiktoken.get_encoding("cl100k_base")


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 120) -> list[dict]:
    """Split text into token windows and retain token offsets for citations."""
    if chunk_size <= 0 or overlap < 0 or overlap >= chunk_size:
        raise ValueError("Require chunk_size > overlap >= 0")
    tokens = _ENCODER.encode(text)
    if not tokens:
        return []
    step = chunk_size - overlap
    chunks = []
    for start in range(0, len(tokens), step):
        end = min(start + chunk_size, len(tokens))
        piece = _ENCODER.decode(tokens[start:end]).strip()
        if piece:
            chunks.append({"text": piece, "token_start": start, "token_end": end})
        if end == len(tokens):
            break
    return chunks


def estimate_tokens(text: str) -> int:
    return len(_ENCODER.encode(text or ""))
