"""Extract plain text from PDFs for the RAG mini project."""

from __future__ import annotations

from pathlib import Path

from pypdf import PdfReader


def pdf_to_text(path: Path) -> str:
    reader = PdfReader(str(path))
    parts: list[str] = []
    for page in reader.pages:
        t = page.extract_text() or ""
        parts.append(t)
    return "\n\n".join(parts).strip()


def load_pdfs_from_dir(directory: Path) -> dict[str, str]:
    """Return mapping filename -> full text for all PDFs in folder."""
    out: dict[str, str] = {}
    for pdf in sorted(directory.glob("*.pdf")):
        out[pdf.name] = pdf_to_text(pdf)
    return out
