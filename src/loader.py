"""Estrazione del testo dai PDF, pagina per pagina."""

from __future__ import annotations

from dataclasses import dataclass
from io import BytesIO

from pypdf import PdfReader
from pypdf.errors import PdfReadError


@dataclass(frozen=True)
class PDFPage:
    """Testo estratto da una pagina PDF, numerata a partire da uno."""

    page_number: int
    text: str


def extract_pdf_pages(content: bytes, file_name: str = "documento.pdf") -> list[PDFPage]:
    """Estrae il testo di ogni pagina o segnala chiaramente un PDF non leggibile."""
    if not content:
        raise ValueError(f"Il PDF '{file_name}' è vuoto.")

    try:
        reader = PdfReader(BytesIO(content))
        pages = [
            PDFPage(page_number=index, text=(page.extract_text() or "").strip())
            for index, page in enumerate(reader.pages, start=1)
        ]
    except (PdfReadError, OSError, ValueError) as error:
        raise ValueError(f"Impossibile leggere il PDF '{file_name}': {error}") from error

    if not any(page.text for page in pages):
        raise ValueError(f"Il PDF '{file_name}' non contiene testo estraibile.")
    return [page for page in pages if page.text]
