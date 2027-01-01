from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent


@dataclass(frozen=True)
class ChronisConfig:

    data_dir: Path = Path(os.environ.get("CHRONIS_DATA_DIR", str(BASE_DIR / "data")))
    runtime_dir: Path = Path(os.environ.get("CHRONIS_RUNTIME_DIR", str(BASE_DIR / "data" / "runtime")))
    reports_dir: Path = Path(os.environ.get("CHRONIS_REPORTS_DIR", str(BASE_DIR / "reports")))
    dataset_filename: str = "dataset.jsonl"
    evaluation_filename: str = "evaluation.jsonl"
    db_filename: str = "chronis_memory.db"

    timezone_policy: str = "UTC"

    bm25_k1: float = 1.5
    bm25_b: float = 0.75

    embedding_backend: str = os.environ.get("CHRONIS_EMBEDDING_BACKEND", "auto")
    sentence_transformer_model: str = os.environ.get(
        "CHRONIS_ST_MODEL", "all-MiniLM-L6-v2"
    )
    svd_components: int = 32

    rrf_k: int = 60
    bm25_weight: float = 1.0
    semantic_weight: float = 1.0
    default_top_k: int = 5
    eval_k_values: tuple = (3, 5)

    min_supported_score: float = 0.14
    min_uncertain_score: float = 0.08
    summary_cache_max_entries: int = 128

    @property
    def dataset_path(self) -> Path:
        return self.data_dir / self.dataset_filename

    @property
    def evaluation_path(self) -> Path:
        return self.data_dir / self.evaluation_filename

    @property
    def db_path(self) -> Path:
        return self.runtime_dir / self.db_filename

DEFAULT_CONFIG = ChronisConfig()
