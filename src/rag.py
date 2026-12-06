"""Pipeline RAG: recupero dei chunk, prompt e risposta con fonti."""

from __future__ import annotations

from dataclasses import dataclass

from src.llm import generate_response
from src.vectorstore import RetrievedChunk, VectorStore

SYSTEM_PROMPT = (
    "Rispondi solo usando il contesto fornito. "
    "Se la risposta non è nel contesto, rispondi che non hai trovato "
    "l'informazione nei documenti. Rispondi in italiano."
)
TOP_K = 4


@dataclass(frozen=True)
class RagResponse:
    """Risposta generata e chunk usati come fonti."""

    answer: str
    sources: list[RetrievedChunk]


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
) -> RagResponse:
    """Recupera i quattro chunk più simili e genera una risposta grounded."""
    if not question.strip():
        raise ValueError("La domanda non può essere vuota.")
    sources = vectorstore.query(question, top_k=TOP_K)
    prompt = build_user_prompt(question, sources)
    answer = generate_response(SYSTEM_PROMPT, prompt)
    return RagResponse(answer=answer, sources=sources)
