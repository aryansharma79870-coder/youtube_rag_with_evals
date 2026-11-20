"""Multi-video corpus: lifecycle of indexed videos + cross-video question answering.

Layering: this module is the *application* layer over the shared RAG core. It owns no retrieval
or generation algorithms of its own:

  indexing      -> ``YouTubeRAG`` (transcript cache, chunking, Chroma, BM25)       [rag_pipeline]
  retrieval     -> ``GlobalRetriever`` (one candidate pool, shared reranker)       [multivideo]
  prompting     -> ``build_multivideo_prompt``                                     [prompts]
  budgets/cites -> ``RuntimeBudget``, ``validate_citations``, monitor              [budget/citations]

Access control is NOT done here: every read takes an explicit ``video_ids`` scope chosen by the
caller (``library.LibraryService`` derives it from the authenticated user's library). ``None`` is
rejected rather than meaning "everything".
"""
from __future__ import annotations

import os
import re
import sys
import threading
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Callable, Optional, Sequence

from langchain_core.documents import Document

from budget import BudgetExceeded, RuntimeBudget, fit_docs_to_budget
from citations import strip_invalid_markers, validate_citations
from config import gen_model, product_rag_config
from errors import UserFacingError
from ingestion import canonical_url, extract_video_id
from llm import get_llm
from multivideo import GlobalRetriever, SourceRef, build_sources, mmr_select  # noqa: F401 (re-export)
from prompts import NOT_IN_VIDEO, build_multivideo_prompt
from rag_pipeline import PRICE_PER_M_TOKENS, RagResult, _LLMCall, rewrite_followup
from youtube_meta import VideoInfo, fallback_info, fetch_video_info


class VideoLoadError(UserFacingError):
    """A video could not be loaded or indexed."""


@dataclass
class VideoMeta:
    video_id: str
    title: str
    duration_s: float
    channel: str = ""
    added_at: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    url: str = ""
    thumbnail_url: str = ""
    title_verified: bool = False


@dataclass
class CorpusHit:
    video_id: str
    video_title: str
    doc: Document
    rrf_score: float
    rank: int


@dataclass
class CorpusAnswer:
    question: str
    answer: str
    hits: list[CorpusHit]
    latency_s: float
    cost_usd: float
    sources: list[SourceRef] = field(default_factory=list)       # what marker [n] points at
    citations: Optional[dict] = None                              # validate_citations(...).as_dict()
    citations_by_video: dict[str, list[int]] = field(default_factory=dict)
    docs: list = field(default_factory=list)
    request_id: str = ""
    rewritten_query: str = ""
    input_tokens: int = 0
    output_tokens: int = 0
    abstained: bool = False
    context_truncated: bool = False


def _approx_duration(segments: list[dict]) -> float:
    for seg in reversed(segments):
        if seg.get("end_s") is not None:
            return float(seg["end_s"])
    return 0.0


class VideoCorpus:
    """Registry of indexed videos with lazy, thread-safe loading."""

    def __init__(self, default_gen_model: Optional[str] = None,
                 default_rag_kwargs: Optional[dict] = None, *,
                 rag_factory: Callable[[str], Any] | None = None,
                 meta_fetcher: Callable[[str], VideoInfo] | None = None,
                 llm: Any = None, embed: Callable[[list[str]], list[list[float]]] | None = None,
                 persist_directory: str | None = None) -> None:
        self._rags: dict[str, Any] = {}
        self._meta: dict[str, VideoMeta] = {}
        self._lock = threading.RLock()
        self._build_locks: dict[str, threading.Lock] = {}
        self._gen_model = default_gen_model or gen_model()
        self._rag_kwargs = default_rag_kwargs or {}
        self._persist = persist_directory
        self._factory = rag_factory
        self._meta_fetcher = meta_fetcher or fetch_video_info
        self._llm = llm
        self._embed = embed
        self._retriever = GlobalRetriever(self._rags, embed=self._embed_texts,
                                          titles=self._title_of)

    # ------------------------------------------------------------------ plumbing
    def _title_of(self, video_id: str) -> str:
        meta = self._meta.get(video_id)
        return meta.title if meta else video_id

    def _embed_texts(self, texts: list[str]) -> list[list[float]]:
        fn = self._embed
        if fn is None:
            with self._lock:
                rag = next(iter(self._rags.values()), None)
            emb = getattr(rag, "_embedding", None)
            if emb is None:
                raise RuntimeError("no embedding model available")
            fn = emb.embed_documents
        return fn(texts)

    def _build_rag(self, video_id: str):
        url = canonical_url(video_id)
        if self._factory is not None:
            return self._factory(url)
        from rag_pipeline import YouTubeRAG
        cfg = product_rag_config(url, persist_directory=self._persist or os.getenv("RAG_CHROMA_DIR", "./chroma_db"))
        for key, value in self._rag_kwargs.items():
            setattr(cfg, key, value)
        return YouTubeRAG(cfg)

    # ------------------------------------------------------------------ lifecycle
    def is_loaded(self, video_id: str) -> bool:
        with self._lock:
            return video_id in self._rags

    def loaded_ids(self) -> list[str]:
        with self._lock:
            return list(self._rags)

    def ensure_loaded(self, video_id: str, info: VideoInfo | None = None) -> VideoMeta:
        """Make ``video_id`` searchable, building it from the transcript cache / persistent Chroma.

        Idempotent and thread-safe: concurrent callers for one video build it once. ``info``
        (title/thumbnail already known, e.g. from SQLite) avoids a network metadata call.
        """
        with self._lock:
            if video_id in self._rags:
                return self._meta[video_id]
            build_lock = self._build_locks.setdefault(video_id, threading.Lock())
        with build_lock:
            with self._lock:
                if video_id in self._rags:
                    return self._meta[video_id]
            try:
                rag = self._build_rag(video_id)
            except UserFacingError as exc:          # specific, safe reason (e.g. captions disabled)
                print(f"[corpus] load {video_id} failed: {exc}", file=sys.stderr)
                raise VideoLoadError(str(exc)) from exc
            except Exception as exc:  # noqa: BLE001
                print(f"[corpus] load {video_id} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                raise VideoLoadError(
                    "Could not load this video. It may have no public captions, be private, or "
                    "YouTube may be blocking the server. Try again or use another video.") from exc
            segments = rag.doc.metadata.get("segments", [])
            if info is None:
                info = self._meta_fetcher(video_id) or fallback_info(video_id)
            meta = VideoMeta(video_id=video_id, title=info.title, duration_s=_approx_duration(segments),
                             channel=info.channel, url=canonical_url(video_id),
                             thumbnail_url=info.thumbnail_url, title_verified=info.verified)
            with self._lock:
                self._rags.setdefault(video_id, rag)
                self._meta.setdefault(video_id, meta)
                return self._meta[video_id]

    def add_video(self, url: str, **rag_kwargs) -> VideoMeta:
        """Index a video (idempotent). ``rag_kwargs`` override config for this call's build only."""
        video_id = extract_video_id(url)
        if rag_kwargs:
            old = self._rag_kwargs
            self._rag_kwargs = {**old, **rag_kwargs}
            try:
                return self.ensure_loaded(video_id)
            finally:
                self._rag_kwargs = old
        return self.ensure_loaded(video_id)

    def unload_video(self, video_id: str) -> None:
        """Drop a video from memory (its persisted index and library rows are untouched)."""
        with self._lock:
            self._rags.pop(video_id, None)
            self._meta.pop(video_id, None)

    def remove_video(self, video_id: str) -> None:
        with self._lock:
            if video_id not in self._rags:
                raise KeyError(f"Video {video_id!r} is not in the corpus.")
        self.unload_video(video_id)

    def list_videos(self, video_ids: Sequence[str] | None = None) -> list[VideoMeta]:
        with self._lock:
            metas = list(self._meta.values())
        if video_ids is None:
            return metas
        allowed = set(video_ids)
        return [m for m in metas if m.video_id in allowed]

    def get_meta(self, video_id: str) -> VideoMeta | None:
        return self._meta.get(video_id)

    # ------------------------------------------------------------------ transcript access
    def _rag(self, video_id: str):
        with self._lock:
            rag = self._rags.get(video_id)
        if rag is None:
            raise KeyError(f"Video {video_id!r} is not in the corpus.")
        return rag

    def get_window(self, video_id: str, start_s: float, end_s: float) -> str:
        segments = self._rag(video_id).doc.metadata.get("segments", [])
        parts = []
        for seg in segments:
            if "start_s" not in seg:
                continue
            s0, s1 = float(seg["start_s"]), float(seg.get("end_s", seg["start_s"]))
            if s0 <= end_s and s1 >= start_s and str(seg.get("text", "")).strip():
                parts.append(str(seg["text"]).strip())
        return " ".join(parts)

    def timed_transcript(self, video_id: str, block_s: float = 30.0) -> list[tuple[float, str]]:
        """The full transcript as ``(start_seconds, text)`` blocks of ~``block_s`` seconds."""
        doc = self._rag(video_id).doc
        segments = [s for s in doc.metadata.get("segments", []) if s.get("text")]
        timed = [s for s in segments if "start_s" in s]
        if not timed:                                      # old .txt cache: no times available
            return [(0.0, doc.page_content)] if doc.page_content.strip() else []
        blocks: list[tuple[float, str]] = []
        start, buf = float(timed[0]["start_s"]), []
        for seg in timed:
            if buf and float(seg["start_s"]) - start >= block_s:
                blocks.append((start, " ".join(buf)))
                start, buf = float(seg["start_s"]), []
            buf.append(str(seg["text"]).strip())
        if buf:
            blocks.append((start, " ".join(buf)))
        return blocks

    # ------------------------------------------------------------------ search
    @staticmethod
    def _require_scope(video_ids: Sequence[str] | None) -> list[str]:
        if video_ids is None:
            raise ValueError("video_ids is required: pass the caller's authorised video ids "
                             "(an empty list searches nothing).")
        return list(video_ids)

    def search(self, query: str, k: int = 6, video_ids: Sequence[str] | None = None,
               fetch_k: int | None = None, balanced: bool = False) -> list[CorpusHit]:
        scope = self._require_scope(video_ids)
        with self._lock:
            ids = [v for v in scope if v in self._rags]
        if not ids:
            return []
        docs = self._retriever.search(query, k=k, video_ids=ids, balanced=balanced)
        return [CorpusHit(video_id=d.metadata.get("video_id", ""),
                          video_title=d.metadata.get("video_title", ""), doc=d,
                          rrf_score=float(d.metadata.get("rerank_score",
                                                         d.metadata.get("rrf_score", 0.0)) or 0.0),
                          rank=i) for i, d in enumerate(docs, 1)]

    # ------------------------------------------------------------------ ask
    def _get_llm(self, max_output_tokens: int, timeout: float | None):
        return self._llm or get_llm(self._gen_model, max_output_tokens=max_output_tokens,
                                    timeout=timeout)

    def ask_corpus(self, question: str, k: int = 6, video_ids: Sequence[str] | None = None,
                   history: Sequence[str] | None = None, max_output_tokens: int = 800,
                   request_timeout_s: float = 60.0, max_context_chars: int = 16_000,
                   citation_tolerance_s: float = 5.0, session_id: str | None = None,
                   balanced: bool = False) -> CorpusAnswer:
        """Answer across the videos in ``video_ids`` with validated, attributable citations."""
        scope = self._require_scope(video_ids)
        question = (question or "").strip()
        if not question:
            raise UserFacingError("Type a question first.")
        request_id = uuid.uuid4().hex[:12]
        budget = RuntimeBudget(max_seconds=request_timeout_s, max_context_chars=max_context_chars,
                               max_output_tokens=max_output_tokens)
        t0 = time.perf_counter()

        llm = self._get_llm(max_output_tokens, request_timeout_s or None)
        tracker = _LLMCall(llm, deadline=budget.deadline)
        query = question
        if history:
            budget.check("query_rewrite")
            try:
                query = rewrite_followup(question, list(history), tracker)
            except BudgetExceeded:
                raise
            except Exception as exc:  # noqa: BLE001 - rewrite is an optimisation; keep the question
                print(f"[corpus] query rewrite failed: {type(exc).__name__}", file=sys.stderr)

        budget.check("retrieval")
        t1 = time.perf_counter()
        hits = self.search(query, k=k, video_ids=scope, balanced=balanced)
        t2 = time.perf_counter()

        if not hits:
            return CorpusAnswer(question=question, answer=NOT_IN_VIDEO, hits=[],
                                latency_s=time.perf_counter() - t0, cost_usd=0.0,
                                request_id=request_id, rewritten_query=query,
                                citations={"ok": True, "markers": [], "invalid_markers": [],
                                           "abstained": True}, abstained=True)

        docs, _, truncated = fit_docs_to_budget([h.doc for h in hits], max_context_chars)
        budget.check("generation")
        resp = tracker.invoke(build_multivideo_prompt(question, docs, history))
        from llm import message_text
        answer = message_text(resp).strip()
        if not answer:
            raise UserFacingError("The model returned an empty answer. Please try again.")

        report = validate_citations(answer, docs, citation_tolerance_s)
        if report.invalid_markers:
            answer, removed = strip_invalid_markers(answer, report)
            report = validate_citations(answer, docs, citation_tolerance_s)
            report.stripped = removed

        sources = build_sources(docs)
        by_video: dict[str, list[int]] = {}
        for n in report.markers:
            if 1 <= n <= len(sources):
                by_video.setdefault(sources[n - 1].video_id, [])
                if n not in by_video[sources[n - 1].video_id]:
                    by_video[sources[n - 1].video_id].append(n)

        p_in, p_out = PRICE_PER_M_TOKENS.get(self._gen_model, (0.0, 0.0))
        cost = (tracker.in_tok * p_in + tracker.out_tok * p_out) / 1_000_000
        latency = time.perf_counter() - t0
        result = CorpusAnswer(
            question=question, answer=answer, hits=hits, latency_s=latency, cost_usd=cost,
            sources=sources, citations=report.as_dict(), citations_by_video=by_video, docs=docs,
            request_id=request_id, rewritten_query=query, input_tokens=tracker.in_tok,
            output_tokens=tracker.out_tok, abstained=report.abstained, context_truncated=truncated)

        if os.getenv("RAG_LOG", "0") == "1":              # Level-4 capture, same schema as the demo
            from monitor import log_interaction
            log_interaction(RagResult(
                question=question, answer=answer, docs=docs, latency_s=latency, retrieve_s=t2 - t1,
                input_tokens=tracker.in_tok, output_tokens=tracker.out_tok, cost_usd=cost,
                config="corpus_multivideo", request_id=request_id, prompt_version="multi",
                citations=report.as_dict(), context_truncated=truncated), session_id=session_id)
        return result
