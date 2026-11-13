"""LEVEL 4 (online) - capture. Turn on with RAG_LOG=1. Append-only JSONL: one row per interaction, one per feedback.
Same data could go to LangSmith / Langfuse; this keeps it dependency-free and gives the offline judge something to sample.

Privacy / ops defaults:
  * retrieved contexts are NOT logged unless RAG_LOG_CONTEXTS=1 (judging needs them; normal serving does not);
  * the file rotates at RAG_LOG_MAX_BYTES with RAG_LOG_BACKUPS old files, so it cannot grow forever;
  * every row carries the request_id from the pipeline so API logs, traces and JSONL can be joined.
"""
import json
import os
import time
import uuid
from pathlib import Path

LOG_PATH = Path(os.getenv("RAG_LOG_DIR", "logs")) / "interactions.jsonl"
APP_VERSION = os.getenv("APP_VERSION", "dev")
MAX_BYTES = int(os.getenv("RAG_LOG_MAX_BYTES", "20000000"))
BACKUPS = int(os.getenv("RAG_LOG_BACKUPS", "3"))


def _rotated_path(index: int) -> Path:
    return LOG_PATH.with_name(f"{LOG_PATH.name}.{index}")


def _rotate_if_needed():
    """Size-based rotation: interactions.jsonl -> .1 -> .2 ... (cheap, no dependency)."""
    if MAX_BYTES <= 0:
        return
    try:
        if not LOG_PATH.exists() or LOG_PATH.stat().st_size < MAX_BYTES:
            return
    except OSError:
        return
    for index in range(BACKUPS, 0, -1):
        src = LOG_PATH if index == 1 else _rotated_path(index - 1)
        dst = _rotated_path(index)
        if not src.exists():
            continue
        try:
            if dst.exists():
                dst.unlink()
            src.replace(dst)
        except OSError:
            pass        # logging must never break a request


def _append(row):
    LOG_PATH.parent.mkdir(parents=True, exist_ok=True)
    _rotate_if_needed()
    with LOG_PATH.open("a", encoding="utf-8") as f:
        f.write(json.dumps(row, ensure_ascii=False) + "\n")


def _log_contexts() -> bool:
    return os.getenv("RAG_LOG_CONTEXTS", "0") == "1"


def log_interaction(res, session_id=None):
    iid = uuid.uuid4().hex[:12]
    row = {"type": "interaction", "id": iid,
           "request_id": getattr(res, "request_id", None) or iid,
           "ts": time.time(),
           "session_id": session_id or os.getenv("RAG_SESSION", "cli"),
           "version": APP_VERSION, "config": res.config,
           "prompt_version": getattr(res, "prompt_version", None),
           "question": res.question, "answer": res.answer,
           "chunk_ids": [d.metadata.get("chunk_id") for d in res.docs],
           "latency_s": res.latency_s, "input_tokens": res.input_tokens,
           "output_tokens": res.output_tokens, "cost_usd": res.cost_usd,
           "timings": getattr(res, "timings", None),
           "citations": getattr(res, "citations", None),
           "rerank_active": getattr(res, "rerank_active", None),
           "retrieval_degraded": getattr(res, "retrieval_degraded", None),
           "context_chars": getattr(res, "context_chars", None),
           "context_truncated": getattr(res, "context_truncated", None)}
    if _log_contexts():                     # only when you intend to judge/offline-inspect
        row["contexts"] = [d.page_content for d in res.docs]
    _append(row)
    return iid


def log_feedback(interaction_id, thumbs, comment=None):
    """thumbs: +1 / -1"""
    _append({"type": "feedback", "id": interaction_id, "ts": time.time(), "thumbs": thumbs, "comment": comment})
