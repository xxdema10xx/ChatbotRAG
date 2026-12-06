"""Test del chunking del testo."""

import pytest

from src.chunker import chunk_text


def test_chunk_text_respetta_dimensione_e_overlap() -> None:
    text = "abcdefghij"

    chunks = chunk_text(text, chunk_size=6, overlap=2)

    assert chunks == ["abcdef", "efghij"]


def test_chunk_text_normalizza_spazi_e_gestisce_testo_vuoto() -> None:
    assert chunk_text("  una \n frase  ", chunk_size=20, overlap=0) == ["una frase"]
    assert chunk_text(" \n ") == []


def test_chunk_text_rifiuta_parametri_non_validi() -> None:
    with pytest.raises(ValueError):
        chunk_text("testo", chunk_size=0)
    with pytest.raises(ValueError):
        chunk_text("testo", chunk_size=5, overlap=5)
