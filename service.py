"""Product layer for the demo app: video sessions, limits, and answer rendering.

The RAG pipeline is intentionally unchanged. This module adds the things a normal visitor needs:

  * one indexed ``YouTubeRAG`` per video (building one is expensive, asking is not);
  * an LRU session cache so a public demo cannot grow without bound;
  * friendly errors instead of tracebacks;
  * per-browser and process-wide question caps (the Gemini free tier is ~500/day);
  * citations rendered as clickable YouTube timestamp links.

Everything here is UI-independent and testable offline: inject ``factory`` and
``transcript_loader`` in tests, no API key or network required.
"""
from __future__ import annotations

import os
import re
import threading
import time
from collections import OrderedDict
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from ingestion import canonical_url, extract_video_id, get_transcript
from rag_pipeline import RagConfig, RagResult, YouTubeRAG

YOUTUBE_SHORT = "https://youtu.be/{video_id}"

MAX_QUESTION_CHARS = 500
DEFAULT_TRANSCRIPT_CHARS = 500_000       # ~6-7 hours of speech; bounded memory on a free Space
DEFAULT_MAX_SESSIONS = 4                 # each session owns a cross-encoder instance
DEFAULT_QUESTIONS_PER_SESSION = 30
DEFAULT_QUESTIONS_TOTAL = 500            # process-wide demo budget; Gemini free tier is 500/day
MAX_CLIENTS_PER_VIDEO = 1_000            # keeps per-browser counters from growing without bound


# --------------------------------------------------------------------------- errors

class UserFacingError(Exception):
    """An error whose message is safe and useful to show to a visitor."""


class InvalidVideoURL(UserFacingError):
    pass


class TranscriptTooLong(UserFacingError):
    pass


class VideoUnavailable(UserFacingError):
    pass


class SessionNotFound(UserFacingError):
    pass


class QuestionLimit(UserFacingError):
    pass


class DemoQuestionLimit(UserFacingError):
    pass


# --------------------------------------------------------------------------- config

def _env_int(name: str, default: int) -> int:
    return int(os.getenv(name, str(default)))


def _env_float(name: str, default: float) -> float:
    return float(os.getenv(name, str(default)))


def _env_bool(name: str, default: bool = False) -> bool:
    return os.getenv(name, "1" if default else "0").strip().lower() in ("1", "true", "yes", "on")


@dataclass(frozen=True)
class AppConfig:
    max_transcript_chars: int = DEFAULT_TRANSCRIPT_CHARS
    max_sessions: int = DEFAULT_MAX_SESSIONS
    max_questions_per_session: int = DEFAULT_QUESTIONS_PER_SESSION
    max_questions_total: int = DEFAULT_QUESTIONS_TOTAL
    persist_directory: str | None = "./chroma_db"
    show_metrics: bool = False

    def __post_init__(self):
        if self.max_transcript_chars <= 0:
            raise ValueError("max_transcript_chars must be > 0")
        if self.max_sessions <= 0:
            raise ValueError("max_sessions must be > 0")
        if self.max_questions_per_session < 0:
            raise ValueError("max_questions_per_session must be >= 0 (0 = unlimited)")
        if self.max_questions_total < 0:
            raise ValueError("max_questions_total must be >= 0 (0 = unlimited)")

    @classmethod
    def from_env(cls) -> "AppConfig":
        return cls(
            max_transcript_chars=_env_int("RAG_MAX_TRANSCRIPT_CHARS", DEFAULT_TRANSCRIPT_CHARS),
            max_sessions=_env_int("RAG_MAX_SESSIONS", DEFAULT_MAX_SESSIONS),
            max_questions_per_session=_env_int("RAG_MAX_QUESTIONS_PER_SESSION",
                                               DEFAULT_QUESTIONS_PER_SESSION),
            max_questions_total=_env_int("RAG_MAX_QUESTIONS_TOTAL", DEFAULT_QUESTIONS_TOTAL),
            persist_directory=os.getenv("RAG_CHROMA_DIR", "./chroma_db") or None,
            show_metrics=_env_bool("RAG_SHOW_METRICS", False),
        )


def product_rag_config(url: str, *, persist_directory: str | None = "./chroma_db") -> RagConfig:
    """The public-demo defaults: quality first, but with serving limits and no extra LLM loops.

    Query rewriting is enabled only for follow-ups (the pipeline already skips it when history is
    empty). CRAG/Self-RAG calls are opt-in because every extra call spends the free-tier quota.
    """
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
        crag_grade=_env_bool("RAG_CRAG", False),
        self_rag_verify=_env_bool("RAG_SELF_RAG", False),
        prompt_version="v2",
        citation_policy="strip_invalid",
        request_timeout_s=_env_float("RAG_REQUEST_TIMEOUT_S", 60.0),
        max_context_chars=_env_int("RAG_MAX_CONTEXT_CHARS", 12_000),
        max_output_tokens=_env_int("RAG_MAX_OUTPUT_TOKENS", 500),
        persist_directory=persist_directory,
    )


# --------------------------------------------------------------------------- sessions

@dataclass
class VideoSession:
    video_id: str
    url: str
    rag: Any
    transcript_chars: int
    duration_s: float | None = None
    questions_used: int = 0
    question_counts: "OrderedDict[str, int]" = field(default_factory=OrderedDict, repr=False)
    created_at: float = field(default_factory=time.time)
    last_used: float = field(default_factory=time.time)
    lock: Any = field(default_factory=threading.RLock, repr=False)

    def remaining_questions(self, limit: int, client_id: str = "anonymous") -> int | None:
        if limit <= 0:
            return None
        used = self.question_counts.get(client_id, 0)
        return max(0, limit - used)


class SessionCache:
    """Thread-safe LRU cache of indexed videos, plus the demo's question budgets."""

    def __init__(self, config: AppConfig | None = None,
                 factory: Callable[[str], Any] | None = None,
                 transcript_loader: Callable[[str], list] | None = None):
        self.cfg = config or AppConfig.from_env()
        self._factory = factory
        self._loader = transcript_loader or get_transcript
        self._sessions: "OrderedDict[str, VideoSession]" = OrderedDict()
        self._build_locks: dict[str, threading.Lock] = {}
        self._lock = threading.RLock()
        self.total_questions = 0

    # ---------------------------------------------------------------- reads
    def __len__(self) -> int:
        with self._lock:
            return len(self._sessions)

    def active_ids(self) -> list[str]:
        with self._lock:
            return list(self._sessions)

    def get(self, url: str) -> VideoSession:
        video_id = normalize_video_id(url)
        with self._lock:
            session = self._sessions.get(video_id)
            if session is not None:
                self._touch_locked(video_id, session)
                return session
            build_lock = self._build_locks.setdefault(video_id, threading.Lock())

        try:
            # Build outside the global lock so one slow video does not block every other visitor.
            with build_lock:
                with self._lock:
                    session = self._sessions.get(video_id)
                    if session is not None:
                        self._touch_locked(video_id, session)
                        return session
                session = self._build(video_id)
                with self._lock:
                    self._sessions[video_id] = session
                    self._touch_locked(video_id, session)
                    self._evict_locked()
                return session
        finally:
            with self._lock:
                if self._build_locks.get(video_id) is build_lock:
                    self._build_locks.pop(video_id, None)

    def get_by_id(self, video_id: str) -> VideoSession:
        with self._lock:
            session = self._sessions.get(video_id)
            if session is None:
                raise SessionNotFound("This video session has expired. Load the video again.")
            self._touch_locked(video_id, session)
            return session

    def drop(self, video_id: str) -> None:
        with self._lock:
            self._sessions.pop(video_id, None)

    def clear(self) -> None:
        with self._lock:
            self._sessions.clear()

    # ---------------------------------------------------------------- writes
    def ask(self, video_id: str, question: str,
            history: list[str] | None = None, *,
            client_id: str = "anonymous") -> tuple[VideoSession, RagResult]:
        question = (question or "").strip()
        if not question:
            raise UserFacingError("Type a question first.")
        if len(question) > MAX_QUESTION_CHARS:
            raise UserFacingError(
                f"Questions must be {MAX_QUESTION_CHARS} characters or fewer."
            )

        client_id = client_id or "anonymous"
        session = self.get_by_id(video_id)
        with session.lock:
            with self._lock:
                per_session = self.cfg.max_questions_per_session
                used_by_this_client = session.question_counts.get(client_id, 0)
                if per_session > 0 and used_by_this_client >= per_session:
                    raise QuestionLimit(
                        f"This session has used all {per_session} questions. "
                        "Load another video to keep chatting."
                    )
                total = self.cfg.max_questions_total
                if total > 0 and self.total_questions >= total:
                    raise DemoQuestionLimit(
                        "The public demo has reached its question budget for now. "
                        "Please try again later."
                    )
                # Count before the call: a quota/network failure still consumed a request.
                session.question_counts[client_id] = used_by_this_client + 1
                session.question_counts.move_to_end(client_id)
                while len(session.question_counts) > MAX_CLIENTS_PER_VIDEO:
                    session.question_counts.popitem(last=False)
                session.questions_used += 1
                self.total_questions += 1

            result = session.rag.ask(question, history=history)

        session.last_used = time.time()
        return session, result

    # ---------------------------------------------------------------- internals
    def _build(self, video_id: str) -> VideoSession:
        url = canonical_url(video_id)
        try:
            docs = self._loader(url)
        except Exception as exc:  # noqa: BLE001 - network/caption failures are expected
            raise VideoUnavailable(
                "Could not load this video's transcript. It may have captions disabled, be "
                "private, or YouTube may be blocking the server. Try another public video."
            ) from exc

        if not docs:
            raise VideoUnavailable("This video has no transcript to chat with.")
        doc = docs[0]
        chars = len((doc.page_content or "").strip())
        if chars == 0:
            raise VideoUnavailable("This video has an empty transcript.")
        if chars > self.cfg.max_transcript_chars:
            raise TranscriptTooLong(
                f"This video is too long for the demo ({chars:,} transcript characters; "
                f"the limit is {self.cfg.max_transcript_chars:,}). Try a shorter video."
            )

        try:
            rag = (self._factory(url) if self._factory is not None
                   else YouTubeRAG(product_rag_config(url, persist_directory=self.cfg.persist_directory)))
        except Exception as exc:  # noqa: BLE001
            raise VideoUnavailable(
                "Could not index this video. Please try again in a moment or use another video."
            ) from exc

        return VideoSession(
            video_id=video_id,
            url=url,
            rag=rag,
            transcript_chars=chars,
            duration_s=transcript_duration_s(doc),
        )

    def _touch_locked(self, video_id: str, session: VideoSession) -> None:
        session.last_used = time.time()
        self._sessions.move_to_end(video_id)

    def _evict_locked(self) -> None:
        while len(self._sessions) > self.cfg.max_sessions:
            self._sessions.popitem(last=False)


# --------------------------------------------------------------------------- helpers

def normalize_video_id(url_or_id: str) -> str:
    raw = (url_or_id or "").strip()
    if not raw:
        raise InvalidVideoURL(
            "Paste a public YouTube link, for example https://www.youtube.com/watch?v=..."
        )
    try:
        return extract_video_id(raw)
    except ValueError as exc:
        raise InvalidVideoURL(
            "That does not look like a YouTube link. Paste a URL such as "
            "https://www.youtube.com/watch?v=dQw4w9WgXcQ or a video id."
        ) from exc


def transcript_duration_s(doc) -> float | None:
    ends = []
    for seg in (doc.metadata.get("segments") or []):
        try:
            ends.append(float(seg.get("end_s")))
        except (TypeError, ValueError):
            continue
    return max(ends) if ends else None


def timestamp_url(video_id: str, start_s: float | None = None) -> str:
    base = YOUTUBE_SHORT.format(video_id=video_id)
    if start_s is None:
        return base
    try:
        seconds = max(0, int(round(float(start_s))))
    except (TypeError, ValueError):
        return base
    return f"{base}?t={seconds}"


def format_clock(seconds: float | None) -> str:
    if seconds is None:
        return ""
    try:
        total = max(0, int(round(float(seconds))))
    except (TypeError, ValueError):
        return ""
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes:02d}:{secs:02d}"


def session_status(session: VideoSession, config: AppConfig | None = None,
                   client_id: str = "anonymous") -> str:
    config = config or AppConfig.from_env()
    parts = [f"**Ready** · `{session.video_id}`"]
    if session.duration_s:
        parts.append(f"{session.duration_s / 60:.0f} min")
    remaining = session.remaining_questions(config.max_questions_per_session, client_id)
    if remaining is not None:
        parts.append(f"{remaining} question{'s' if remaining != 1 else ''} left")
    return " · ".join(parts)


def conversation_history(messages: Iterable[dict] | None, max_messages: int = 6) -> list[str]:
    """Turn Gradio chat messages into the plain-text history the rewriter expects.

    Keep only the last few turns, remove the rendered Sources block, and turn citation links back
    into plain ``[n]`` markers so the rewriting prompt is not polluted by URLs.
    """
    out: list[str] = []
    for message in list(messages or [])[-max_messages:]:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).lower()
        content = message.get("content")
        if not isinstance(content, str) or not content.strip():
            continue
        content = re.split(r"\n\n\*\*Sources\*\*", content, maxsplit=1)[0]
        content = re.sub(r"\[(\d+)\]\([^)]*\)", r"[\1]", content)
        content = re.sub(r"\s+", " ", content).strip()[:1200]
        if content:
            out.append(f"{'User' if role == 'user' else 'Assistant'}: {content}")
    return out


# --------------------------------------------------------------------------- rendering

def _escape_markdown_text(text: str) -> str:
    text = re.sub(r"\s+", " ", text or "").strip()
    return (text.replace("\\", "\\\\")
                .replace("[", "\\[")
                .replace("]", "\\]")
                .replace("<", "&lt;")
                .replace(">", "&gt;"))


def _source_indices(result: RagResult) -> list[int]:
    docs = list(getattr(result, "docs", None) or [])
    citations = getattr(result, "citations", None) or {}
    cited = [int(m) for m in citations.get("markers", []) if isinstance(m, int) or str(m).isdigit()]
    indices = []
    for i in cited:
        if 1 <= i <= len(docs) and i not in indices:
            indices.append(i)
    if indices:
        return indices
    return list(range(1, min(len(docs), 3) + 1))


def render_sources(result: RagResult, video_id: str, max_excerpt_chars: int = 220) -> str:
    """Render only the cited excerpts as a compact, clickable source list."""
    citations = getattr(result, "citations", None) or {}
    if citations.get("abstained"):
        return ""
    docs = list(getattr(result, "docs", None) or [])
    indices = _source_indices(result)
    if not indices:
        return ""

    lines = ["", "**Sources**"]
    for i in indices:
        doc = docs[i - 1]
        metadata = getattr(doc, "metadata", {}) or {}
        start = metadata.get("start_s")
        clock = format_clock(start) or "video"
        url = timestamp_url(video_id, start)
        excerpt = _escape_markdown_text((getattr(doc, "page_content", "") or "")[:max_excerpt_chars])
        if len(getattr(doc, "page_content", "") or "") > max_excerpt_chars:
            excerpt += "…"
        lines.append(f"{i}. [{clock}]({url}) — {excerpt}")
    return "\n".join(lines)


def render_answer(result: RagResult, video_id: str, *, show_metrics: bool = False) -> str:
    """Turn a ``RagResult`` into Gradio-friendly Markdown with clickable citations."""
    answer = (result.answer or "").strip()
    docs = list(getattr(result, "docs", None) or [])
    citations = getattr(result, "citations", None) or {}

    def link_marker(match: re.Match) -> str:
        index = int(match.group(1))
        if not 1 <= index <= len(docs):
            return match.group(0)
        metadata = getattr(docs[index - 1], "metadata", {}) or {}
        return f"[{index}]({timestamp_url(video_id, metadata.get('start_s'))})"

    answer = re.sub(r"\[(\d+)\]", link_marker, answer)
    text = answer + render_sources(result, video_id)

    if show_metrics:
        degraded = " · reranker unavailable" if getattr(result, "retrieval_degraded", False) else ""
        text += (
            f"\n\n*{getattr(result, 'latency_s', 0.0):.1f}s · "
            f"{getattr(result, 'input_tokens', 0)} in / {getattr(result, 'output_tokens', 0)} out tokens · "
            f"${getattr(result, 'cost_usd', 0.0):.6f}{degraded}*"
        )
    return text


def friendly_error(exc: BaseException) -> str:
    """Map internal failures to short messages that never expose keys or tracebacks."""
    if isinstance(exc, UserFacingError):
        return str(exc)

    text = f"{type(exc).__name__} {exc}".lower()
    if any(marker in text for marker in ("429", "resource_exhausted", "quota", "rate limit")):
        return ("The demo has reached its Gemini quota for now. Please try again later, "
                "or use a shorter question.")
    if any(marker in text for marker in ("api key", "unauthenticated", "permission denied", "401")):
        return ("The demo's language model is not configured correctly. "
                "The server administrator needs to check the API key.")
    if "budget" in text or "deadline" in text or "timeout" in text or "timed out" in text:
        return "That request took too long. Try a shorter question or a shorter video."
    if "transcript" in text:
        return ("Could not read this video's transcript. It may have captions disabled, be "
                "private, or YouTube may be blocking the server.")
    return "Something went wrong. Please try again in a moment."


def missing_api_key() -> bool:
    return not (os.getenv("GOOGLE_API_KEY") or os.getenv("GEMINI_API_KEY"))
