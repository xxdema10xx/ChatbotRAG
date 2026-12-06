"""Pipeline RAG: recupero dei chunk, prompt e risposta con fonti."""

from __future__ import annotations

import os
from dataclasses import dataclass

from dotenv import load_dotenv

from src.llm import generate_response
from src.vectorstore import RetrievedChunk, VectorStore

load_dotenv()

SYSTEM_PROMPT = (
    "Rispondi solo usando il contesto fornito. "
    "Se la risposta non è nel contesto, rispondi che non hai trovato "
    "l'informazione nei documenti. Rispondi in italiano."
)
TOP_K_ENV = "TOP_K"
DEFAULT_TOP_K = 6
MIN_TOP_K = 1
MAX_TOP_K = 10


@dataclass(frozen=True)
class RagResponse:
    """Risposta generata e chunk usati come fonti."""

    answer: str
    sources: list[RetrievedChunk]


def get_default_top_k() -> int:
    """Legge da ambiente il valore iniziale di TOP_K e ne verifica i limiti."""
    raw_top_k = os.getenv(TOP_K_ENV, str(DEFAULT_TOP_K))
    try:
        top_k = int(raw_top_k)
    except ValueError as error:
        raise ValueError(f"{TOP_K_ENV} deve essere un numero intero tra 1 e 10.") from error
    if not MIN_TOP_K <= top_k <= MAX_TOP_K:
        raise ValueError(f"{TOP_K_ENV} deve essere compreso tra 1 e 10.")
    return top_k


def build_user_prompt(question: str, chunks: list[RetrievedChunk]) -> str:
    """Costruisce il messaggio utente con contesto e domanda."""
    context = "\n\n".join(
        (
            f"[Fonte: {chunk.metadata.get('file_name', 'File sconosciuto')}, "
            f"pagina {chunk.metadata.get('page', 'N/D')}]\n{chunk.text}"
        )
        for chunk in chunks
    )
    return f"Contesto recuperato:\n{context}\n\nDomanda:\n{question}"


def answer_question(
    question: str,
    vectorstore: VectorStore,
    top_k: int | None = None,
) -> RagResponse:
    """Recupera i chunk più simili e genera una risposta grounded."""
    if not question.strip():
        raise ValueError("La domanda non può essere vuota.")
    chunk_count = get_default_top_k() if top_k is None else top_k
    if not MIN_TOP_K <= chunk_count <= MAX_TOP_K:
        raise ValueError(f"top_k deve essere compreso tra {MIN_TOP_K} e {MAX_TOP_K}.")
    sources = vectorstore.query(question, top_k=chunk_count)
    prompt = build_user_prompt(question, sources)
    answer = generate_response(SYSTEM_PROMPT, prompt)
    return RagResponse(answer=answer, sources=sources)
