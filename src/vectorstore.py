"""Persistenza e ricerca semantica dei chunk con ChromaDB."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import chromadb

CHROMA_PATH = Path("./chroma_db")
COLLECTION_NAME = "documenti_pdf"


@dataclass(frozen=True)
class RetrievedChunk:
    """Chunk di testo con metadati e identificativo persistente."""

    text: str
    metadata: dict[str, Any]
    chunk_id: str = ""


class VectorStore:
    """Interfaccia minima per aggiungere e recuperare chunk da Chroma."""

    def __init__(self, path: Path = CHROMA_PATH) -> None:
        self._client = chromadb.PersistentClient(path=str(path))
        # Senza embedding_function Chroma usa il proprio embedding predefinito.
        self._collection = self._client.get_or_create_collection(name=COLLECTION_NAME)

    def add_chunks(self, chunks: list[RetrievedChunk]) -> None:
        """Aggiunge o aggiorna i chunk evitando duplicati in caso di reindicizzazione."""
        if not chunks:
            return
        ids = [chunk.chunk_id for chunk in chunks]
        if any(not chunk_id for chunk_id in ids):
            raise ValueError("Ogni chunk deve avere un identificativo non vuoto.")
        self._collection.upsert(
            ids=ids,
            documents=[chunk.text for chunk in chunks],
            metadatas=[chunk.metadata for chunk in chunks],
        )

    def query(self, question: str, top_k: int = 4) -> list[RetrievedChunk]:
        """Restituisce i chunk più simili alla domanda."""
        if top_k <= 0:
            raise ValueError("top_k deve essere maggiore di zero.")
        if self.count() == 0:
            raise ValueError("Non ci sono documenti indicizzati.")

        result = self._collection.query(
            query_texts=[question],
            n_results=min(top_k, self.count()),
            include=["documents", "metadatas"],
        )
        documents = result.get("documents") or [[]]
        metadatas = result.get("metadatas") or [[]]
        ids = result.get("ids") or [[]]
        return [
            RetrievedChunk(
                text=text,
                metadata=metadata or {},
                chunk_id=ids[0][index],
            )
            for index, (text, metadata) in enumerate(
                zip(documents[0], metadatas[0])
            )
        ]

    def count(self) -> int:
        """Restituisce il numero di chunk persistiti."""
        return self._collection.count()
