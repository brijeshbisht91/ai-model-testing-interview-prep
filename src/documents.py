"""Load knowledge-base documents from a folder (PDF + plain text for demos)."""

from __future__ import annotations

from pathlib import Path

from .pdf_ingest import pdf_to_text


def load_documents_from_dir(directory: Path) -> dict[str, str]:
    """
    Loads:
    - *.pdf via pypdf
    - *.txt / *.md as UTF-8 text

    This lets you run the RAG demo immediately without preparing PDFs.
    """
    out: dict[str, str] = {}
    for path in sorted(directory.iterdir()):
        if not path.is_file():
            continue
        suf = path.suffix.lower()
        if suf == ".pdf":
            out[path.name] = pdf_to_text(path)
        elif suf in {".txt", ".md"}:
            out[path.name] = path.read_text(encoding="utf-8", errors="replace").strip()
    return out
