"""Suddivisione del testo in segmenti sovrapposti."""

from __future__ import annotations

DEFAULT_CHUNK_SIZE = 800
DEFAULT_CHUNK_OVERLAP = 100


def chunk_text(
    text: str,
    chunk_size: int = DEFAULT_CHUNK_SIZE,
    overlap: int = DEFAULT_CHUNK_OVERLAP,
) -> list[str]:
    """Divide il testo in chunk di lunghezza massima con overlap configurabile."""
    if chunk_size <= 0:
        raise ValueError("chunk_size deve essere maggiore di zero.")
    if overlap < 0 or overlap >= chunk_size:
        raise ValueError("overlap deve essere non negativo e minore di chunk_size.")

    normalized_text = " ".join(text.split())
    if not normalized_text:
        return []

    chunks: list[str] = []
    start = 0
    while start < len(normalized_text):
        end = min(start + chunk_size, len(normalized_text))
        chunks.append(normalized_text[start:end])
        if end == len(normalized_text):
            break
        start = end - overlap
    return chunks
