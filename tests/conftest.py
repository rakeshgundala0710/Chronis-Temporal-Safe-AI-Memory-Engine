from __future__ import annotations

import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parent.parent
SRC = ROOT / "src"
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from chronis.answering import MemoryEngine


@pytest.fixture
def dataset_path() -> Path:
    return ROOT / "data" / "dataset.jsonl"


@pytest.fixture
def eval_path() -> Path:
    return ROOT / "data" / "evaluation.jsonl"


@pytest.fixture
def engine(tmp_path: Path, dataset_path: Path):

    db_path = tmp_path / "test_chronis.db"
    eng = MemoryEngine(db_path=db_path, embedding_mode="tfidf_svd_fallback")
    eng.ingest(dataset_path, reset_store=True)
    yield eng
    eng.close()
