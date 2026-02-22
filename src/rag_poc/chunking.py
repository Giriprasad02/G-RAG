from __future__ import annotations


def chunk_text(text: str, chunk_size: int, overlap: int) -> list[str]:
    """
    Character-based sliding-window chunker.

    Args:
        text: Raw document text.
        chunk_size: Max characters per chunk.
        overlap: Characters to overlap between consecutive chunks.

    Returns:
        List of non-empty chunk strings.

    Raises:
        ValueError: If chunk_size < 1 or overlap >= chunk_size.

    Notes:
        - Fast and predictable; no model tokenizer required.
        - Swap for a token-based splitter (e.g. tiktoken) when you need
          precise LLM context-window control.
    """
    if chunk_size < 1:
        raise ValueError(f"chunk_size must be >= 1, got {chunk_size}")
    if overlap >= chunk_size:
        raise ValueError(
            f"overlap ({overlap}) must be less than chunk_size ({chunk_size})"
        )

    text = text.replace("\r\n", "\n").strip()
    if not text:
        return []

    chunks: list[str] = []
    i = 0
    n = len(text)

    while i < n:
        j = min(i + chunk_size, n)
        chunk = text[i:j].strip()
        if chunk:
            chunks.append(chunk)
        if j == n:
            break
        i = max(0, j - overlap)

    return chunks
