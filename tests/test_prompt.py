"""Test della costruzione del prompt RAG."""

from src.rag import (
    DEFAULT_TOP_K,
    MAX_TOP_K,
    MIN_TOP_K,
    SYSTEM_PROMPT,
    answer_question,
    build_user_prompt,
    get_default_top_k,
)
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


def test_get_default_top_k_usa_default_e_variabile_ambiente(monkeypatch) -> None:
    monkeypatch.delenv("TOP_K", raising=False)
    assert get_default_top_k() == DEFAULT_TOP_K == 6

    monkeypatch.setenv("TOP_K", "3")
    assert get_default_top_k() == 3


def test_get_default_top_k_rifiuta_valori_fuori_intervallo(monkeypatch) -> None:
    monkeypatch.setenv("TOP_K", str(MAX_TOP_K + 1))

    try:
        get_default_top_k()
    except ValueError as error:
        assert "compreso tra 1 e 10" in str(error)
    else:
        raise AssertionError("Era atteso un errore per TOP_K fuori intervallo.")


def test_answer_question_usa_top_k_runtime(monkeypatch) -> None:
    chunk = RetrievedChunk(text="Contesto", metadata={"page": 1})

    class FakeVectorStore:
        requested_top_k = 0

        def query(self, question: str, top_k: int) -> list[RetrievedChunk]:
            self.requested_top_k = top_k
            return [chunk]

    store = FakeVectorStore()
    monkeypatch.setattr("src.rag.generate_response", lambda system, prompt: "Risposta")

    response = answer_question("Domanda?", store, top_k=MIN_TOP_K)

    assert store.requested_top_k == MIN_TOP_K
    assert response.answer == "Risposta"
    assert response.sources == [chunk]
