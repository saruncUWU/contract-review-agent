from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv


PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)


def _int_env(name: str, default: int) -> int:
    try:
        return int(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _float_env(name: str, default: float) -> float:
    try:
        return float(os.environ.get(name, str(default)))
    except (TypeError, ValueError):
        return default


def _bool_env(name: str, default: bool) -> bool:
    value = os.environ.get(name)
    if value is None:
        return default
    return value.strip().lower() not in {"", "0", "false", "no", "off"}


@dataclass(frozen=True)
class Settings:
    project_root: Path
    data_dir: Path
    samples_dir: Path
    static_dir: Path

    llm_api_key: str
    llm_base_url: str
    llm_model: str
    llm_temperature: float
    llm_timeout: float
    llm_enabled: bool

    mineru_base_url: str
    mineru_token: str
    mineru_model_version: str
    mineru_timeout: float

    max_upload_bytes: int
    max_text_chars: int
    max_llm_clauses: int
    max_llm_chars: int
    llm_batch_chars: int
    llm_batch_clauses: int

    max_daily_penalty_rate: float
    max_penalty_ratio: float

    milvus_url: str
    law_collection: str
    law_rag_enabled: bool
    law_top_k: int
    law_min_score: float
    law_excerpt_chars: int
    law_milvus_timeout: float
    bge_m3_path: str
    bge_device: str
    bge_fp16: bool

    @property
    def llm_configured(self) -> bool:
        return self.llm_enabled and bool(
            self.llm_api_key and self.llm_base_url and self.llm_model
        )


def load_settings(data_dir: Path | None = None) -> Settings:
    root = PROJECT_ROOT
    selected_data_dir = data_dir or Path(
        os.environ.get("CONTRACT_DATA_DIR", str(root / "data"))
    ).expanduser()

    return Settings(
        project_root=root,
        data_dir=selected_data_dir.resolve(),
        samples_dir=root / "samples",
        static_dir=root / "static",
        llm_api_key=os.environ.get("OPENAI_API_KEY", "").strip(),
        llm_base_url=os.environ.get("OPENAI_BASE_URL", "").strip(),
        llm_model=(
            os.environ.get("CONTRACT_LLM_MODEL")
            or os.environ.get("LLM_MODEL")
            or os.environ.get("LLM_DEFAULT_MODEL")
            or "qwen-flash"
        ).strip(),
        llm_temperature=_float_env(
            "CONTRACT_LLM_TEMPERATURE",
            _float_env("LLM_DEFAULT_TEMPERATURE", 0.1),
        ),
        llm_timeout=_float_env("LLM_TIMEOUT_SECONDS", 45.0),
        llm_enabled=_bool_env("LLM_ENABLED", True),
        mineru_base_url=os.environ.get(
            "MINERU_BASE_URL", "https://mineru.net/api/v4"
        ).rstrip("/"),
        mineru_token=os.environ.get("MINERU_API_TOKEN", "").strip(),
        mineru_model_version=os.environ.get("MINERU_MODEL_VERSION", "vlm").strip()
        or "vlm",
        mineru_timeout=_float_env("MINERU_TIMEOUT_SECONDS", 180.0),
        max_upload_bytes=_int_env("MAX_UPLOAD_MB", 20) * 1024 * 1024,
        max_text_chars=_int_env("MAX_CONTRACT_CHARS", 300_000),
        max_llm_clauses=_int_env("MAX_LLM_CLAUSES", 80),
        max_llm_chars=_int_env("MAX_LLM_CHARS", 60_000),
        llm_batch_chars=_int_env("LLM_BATCH_CHARS", 5_000),
        llm_batch_clauses=_int_env("LLM_BATCH_CLAUSES", 8),
        max_daily_penalty_rate=_float_env("REVIEW_MAX_DAILY_PENALTY_RATE", 0.005),
        max_penalty_ratio=_float_env("REVIEW_MAX_PENALTY_RATIO", 0.30),
        milvus_url=os.environ.get("MILVUS_URL", "").strip(),
        law_collection=os.environ.get("LAW_COLLECTION", "contract_law").strip()
        or "contract_law",
        law_rag_enabled=_bool_env("LAW_RAG_ENABLED", True),
        law_top_k=_int_env("LAW_TOP_K", 3),
        law_min_score=_float_env("LAW_MIN_SCORE", 0.745),
        law_excerpt_chars=_int_env("LAW_EXCERPT_CHARS", 180),
        law_milvus_timeout=_float_env("LAW_MILVUS_TIMEOUT_SECONDS", 5.0),
        bge_m3_path=os.environ.get("BGE_M3_PATH", "").strip(),
        bge_device=os.environ.get("BGE_DEVICE", "cpu").strip() or "cpu",
        bge_fp16=_bool_env("BGE_FP16", False),
    )
