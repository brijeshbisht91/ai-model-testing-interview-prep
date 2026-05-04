from pathlib import Path

from src.documents import load_documents_from_dir


def test_loads_txt_from_sample_kb() -> None:
    root = Path(__file__).resolve().parents[1]
    docs = load_documents_from_dir(root / "data" / "documents")
    assert "01_fixed_deposit_india.txt" in docs
    assert "fixed deposit" in docs["01_fixed_deposit_india.txt"].lower()
