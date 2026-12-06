"""Test della costruzione del prompt RAG."""

from src.rag import SYSTEM_PROMPT, build_user_prompt
from src.vectorstore import RetrievedChunk


def test_build_user_prompt_include_domanda_e_fonti() -> None:
    chunks = [
        RetrievedChunk(
            text="Il progetto è stato avviato nel 2024.",
            metadata={"file_name": "report.pdf", "page": 2},
        )
    ]

    prompt = build_user_prompt("Quando è stato avviato?", chunks)

    assert "Quando è stato avviato?" in prompt
    assert "Il progetto è stato avviato nel 2024." in prompt
    assert "report.pdf, pagina 2" in prompt


def test_system_prompt_limita_risposta_al_contesto_e_alla_lingua() -> None:
    assert "Rispondi solo usando il contesto fornito" in SYSTEM_PROMPT
    assert "non hai trovato l'informazione nei documenti" in SYSTEM_PROMPT
    assert "Rispondi in italiano" in SYSTEM_PROMPT
