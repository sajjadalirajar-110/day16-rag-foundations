"""Configuration constants and environment-backed settings."""

from __future__ import annotations

import os
from collections.abc import Mapping

from pydantic import BaseModel, Field, model_validator

DEFAULT_CHUNK_SIZE = 12
DEFAULT_CHUNK_OVERLAP = 3
DEFAULT_TOP_K = 3
DEFAULT_MIN_SIMILARITY = 0.1
DEFAULT_DOCUMENTS_DIR = "documents"
DEFAULT_INDEX_PATH = "data/index.json"
DEFAULT_WORKFLOW_DIR = "data/workflows"
DEFAULT_EMBEDDING_DIMENSION = 512
DEFAULT_EMBEDDING_MODEL = "text-embedding-3-small"
DEFAULT_EMBEDDING_BASE_URL = "https://api.openai.com/v1"
DEFAULT_LLM_MODEL = "gpt-4o-mini"
DEFAULT_LLM_BASE_URL = "https://api.openai.com/v1"


class Settings(BaseModel):
    """Validated settings for the RAG demo."""

    chunk_size: int = Field(default=DEFAULT_CHUNK_SIZE, gt=0)
    chunk_overlap: int = Field(default=DEFAULT_CHUNK_OVERLAP, ge=0)
    top_k: int = Field(default=DEFAULT_TOP_K, gt=0)
    min_similarity: float = Field(
        default=DEFAULT_MIN_SIMILARITY, ge=-1.0, le=1.0
    )
    documents_dir: str = DEFAULT_DOCUMENTS_DIR
    index_path: str = DEFAULT_INDEX_PATH
    workflow_dir: str = DEFAULT_WORKFLOW_DIR
    embedding_api_key: str | None = Field(default=None, repr=False)
    llm_api_key: str | None = Field(default=None, repr=False)

    @model_validator(mode="after")
    def validate_overlap(self) -> Settings:
        if self.chunk_overlap >= self.chunk_size:
            msg = "chunk_overlap must be smaller than chunk_size"
            raise ValueError(msg)
        return self

    @classmethod
    def from_env(cls, environ: Mapping[str, str] | None = None) -> Settings:
        """Read settings from an environment mapping."""

        env = os.environ if environ is None else environ
        values = {
            "chunk_size": _read_int(env, "CHUNK_SIZE", DEFAULT_CHUNK_SIZE),
            "chunk_overlap": _read_int(
                env, "CHUNK_OVERLAP", DEFAULT_CHUNK_OVERLAP
            ),
            "top_k": _read_int(env, "TOP_K", DEFAULT_TOP_K),
            "min_similarity": _read_float(
                env, "MIN_SIMILARITY", DEFAULT_MIN_SIMILARITY
            ),
            "documents_dir": env.get("DOCUMENTS_DIR", DEFAULT_DOCUMENTS_DIR),
            "index_path": env.get("INDEX_PATH", DEFAULT_INDEX_PATH),
            "workflow_dir": env.get("WORKFLOW_DIR", DEFAULT_WORKFLOW_DIR),
            "embedding_api_key": env.get("EMBEDDING_API_KEY"),
            "llm_api_key": env.get("LLM_API_KEY"),
        }
        return cls(**values)


def _read_int(env: Mapping[str, str], name: str, default: int) -> int:
    raw_value = env.get(name)
    if raw_value is None:
        return default
    try:
        return int(raw_value)
    except ValueError as exc:
        msg = f"{name} must be an integer, got {raw_value!r}"
        raise ValueError(msg) from exc


def _read_float(env: Mapping[str, str], name: str, default: float) -> float:
    raw_value = env.get(name)
    if raw_value is None:
        return default
    try:
        return float(raw_value)
    except ValueError as exc:
        msg = f"{name} must be a number, got {raw_value!r}"
        raise ValueError(msg) from exc

