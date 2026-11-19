"""Centralised runtime configuration: environment parsing and the product RAG defaults.

Both applications (the public demo and the Learning Assistant) build their pipeline from
``product_rag_config`` so retrieval/generation settings cannot silently drift apart. The eval
harness keeps its own explicit flags (``evals/cli.py``) so saved runs stay reproducible.
"""
from __future__ import annotations

import os
import sys

from dotenv import load_dotenv

load_dotenv()

DEFAULT_GEN_MODEL = "gemini-3.1-flash-lite"


def env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


def gen_model() -> str:
    """The single source of truth for the generation model name."""
    return os.getenv("GEN_MODEL", "").strip() or DEFAULT_GEN_MODEL


def warn_if_model_unpriced(model: str | None = None) -> bool:
    """Cost tracking silently reports $0 for unknown models; say so once on stderr."""
    from rag_pipeline import PRICE_PER_M_TOKENS
    model = model or gen_model()
    if model not in PRICE_PER_M_TOKENS:
        print(f"[config] note: no price table entry for {model!r}; reported cost will be $0.",
              file=sys.stderr)
        return False
    return True


def product_rag_config(url: str, *, persist_directory: str | None = "./chroma_db"):
    """Public-demo defaults: quality first, with serving limits and no extra LLM loops."""
    from rag_pipeline import RagConfig

    return RagConfig(
        video_url=url,
        strategy="time_window",
        chunk_size=500,
        chunk_overlap=100,
        k=4,
        fetch_k=20,
        retrieval_mode=os.getenv("RAG_RETRIEVAL_MODE", "hybrid_rerank"),
        expand_parents=True,
        adaptive_context=True,
        adaptive_margin=5.0,
        query_rewrite=True,
        crag_grade=env_bool("RAG_CRAG", False),
        self_rag_verify=env_bool("RAG_SELF_RAG", False),
        prompt_version="v2",
        citation_policy="strip_invalid",
        request_timeout_s=env_float("RAG_REQUEST_TIMEOUT_S", 60.0),
        max_context_chars=env_int("RAG_MAX_CONTEXT_CHARS", 12_000),
        max_output_tokens=env_int("RAG_MAX_OUTPUT_TOKENS", 500),
        gen_model=gen_model(),
        persist_directory=persist_directory,
    )


def chroma_dir() -> str | None:
    return os.getenv("RAG_CHROMA_DIR", "./chroma_db") or None
