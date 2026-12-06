"""Interfaccia Streamlit per chattare con i PDF indicizzati."""

from __future__ import annotations

import hashlib

import streamlit as st

from src.chunker import DEFAULT_CHUNK_OVERLAP, DEFAULT_CHUNK_SIZE, chunk_text
from src.loader import extract_pdf_pages
from src.rag import RagResponse, answer_question, get_default_top_k
from src.vectorstore import RetrievedChunk, VectorStore


@st.cache_resource
def get_vectorstore() -> VectorStore:
    """Riutilizza la connessione persistente a Chroma durante la sessione."""
    return VectorStore()


def index_uploaded_pdf(vectorstore: VectorStore, file_name: str, content: bytes) -> int:
    """Estrae, divide e salva tutte le pagine di un PDF."""
    pages = extract_pdf_pages(content, file_name)
    document_id = hashlib.sha256(content).hexdigest()
    chunks: list[RetrievedChunk] = []

    for page in pages:
        page_chunks = chunk_text(
            page.text,
            chunk_size=DEFAULT_CHUNK_SIZE,
            overlap=DEFAULT_CHUNK_OVERLAP,
        )
        for chunk_index, text in enumerate(page_chunks):
            chunks.append(
                RetrievedChunk(
                    text=text,
                    metadata={
                        "file_name": file_name,
                        "page": page.page_number,
                        "document_id": document_id,
                    },
                    chunk_id=f"{document_id}-{page.page_number}-{chunk_index}",
                )
            )

    if not chunks:
        raise ValueError(f"Il PDF '{file_name}' non contiene testo indicizzabile.")

    vectorstore.add_chunks(chunks)
    return len(chunks)


def render_sources(sources: list[RetrievedChunk]) -> None:
    """Mostra i riferimenti recuperati sotto la risposta."""
    with st.expander("Fonti"):
        for index, source in enumerate(sources, start=1):
            file_name = source.metadata.get("file_name", "File sconosciuto")
            page = source.metadata.get("page", "N/D")
            st.markdown(f"**{index}. {file_name} — pagina {page}**")
            st.write(source.text)


def render_response(response: RagResponse) -> None:
    """Mostra risposta e fonti associate."""
    st.markdown(response.answer)
    render_sources(response.sources)


def main() -> None:
    """Avvia l'interfaccia del chatbot."""
    st.set_page_config(page_title="ChatbotRAG", page_icon="📚")
    st.title("ChatbotRAG")
    st.caption("Fai domande sui PDF caricati: le risposte sono basate sui documenti.")

    if "messages" not in st.session_state:
        st.session_state.messages = []

    with st.sidebar:
        st.header("Documenti")
        top_k = st.slider(
            "Chunk da recuperare",
            min_value=1,
            max_value=10,
            value=get_default_top_k(),
        )
        uploaded_files = st.file_uploader(
            "Carica uno o più PDF",
            type=["pdf"],
            accept_multiple_files=True,
        )
        if st.button("Indicizza", disabled=not uploaded_files, use_container_width=True):
            vectorstore = get_vectorstore()
            indexed_chunks = 0
            errors: list[str] = []
            progress = st.progress(0)
            for index, uploaded_file in enumerate(uploaded_files, start=1):
                try:
                    indexed_chunks += index_uploaded_pdf(
                        vectorstore,
                        uploaded_file.name,
                        uploaded_file.getvalue(),
                    )
                except (ValueError, OSError) as error:
                    errors.append(f"{uploaded_file.name}: {error}")
                progress.progress(index / len(uploaded_files))

            if indexed_chunks:
                st.success(f"Indicizzazione completata: {indexed_chunks} chunk salvati.")
            for error in errors:
                st.error(error)

        try:
            indexed_count = get_vectorstore().count()
            st.caption(f"Chunk indicizzati: {indexed_count}")
        except (OSError, RuntimeError) as error:
            st.error(f"Impossibile leggere l'archivio documenti: {error}")

        if st.button("Nuova conversazione", use_container_width=True):
            st.session_state.messages = []
            st.rerun()

    for message in st.session_state.messages:
        with st.chat_message(message["role"]):
            if message["role"] == "assistant" and message.get("sources"):
                render_response(
                    RagResponse(
                        answer=message["content"],
                        sources=message["sources"],
                    )
                )
            else:
                st.markdown(message["content"])

    question = st.chat_input("Scrivi una domanda sui tuoi documenti")
    if not question:
        return

    st.session_state.messages.append({"role": "user", "content": question})
    with st.chat_message("user"):
        st.markdown(question)

    with st.chat_message("assistant"):
        try:
            vectorstore = get_vectorstore()
            if vectorstore.count() == 0:
                raise ValueError("Non ci sono documenti indicizzati. Carica e indicizza un PDF.")
            with st.spinner("Cerco nei documenti..."):
                response = answer_question(question, vectorstore, top_k=top_k)
            render_response(response)
            st.session_state.messages.append(
                {
                    "role": "assistant",
                    "content": response.answer,
                    "sources": response.sources,
                }
            )
        except (ValueError, RuntimeError, OSError) as error:
            st.error(str(error))
            st.session_state.messages.append(
                {"role": "assistant", "content": str(error), "sources": []}
            )


if __name__ == "__main__":
    main()
