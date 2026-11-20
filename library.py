"""Per-user library service: the ONLY way the dashboard reaches videos, chats and Studio features.

Security model (C5): every method takes ``user_id`` and derives the searchable scope from that
user's rows in SQLite. A caller-supplied video list can only *narrow* the scope, never widen it,
and an empty library yields an empty scope - never "search everything". Because enforcement lives
here (and in ``DB``'s owner-checked queries) a buggy UI filter cannot leak another user's data.

Restart behaviour (C4): the in-memory corpus is rebuilt lazily from SQLite + the transcript cache
+ persistent Chroma (``rehydrate``), so a restart loses nothing.
"""
from __future__ import annotations

import sys
import time
from dataclasses import dataclass
from typing import Any, Sequence

from agent import AgentConfig, AgentResult, LearningAgent
from agent_tools import (
    QuizQuestion,
    ToolError,
    compare_videos_tool,
    generate_quiz,
    generate_study_guide_tool,
    quiz_to_json,
    search_corpus_tool,
)
from config import env_float
from corpus import CorpusAnswer, VideoCorpus
from escalation import EscalatedAnswer, EscalatingAnswerer
from database import DB
from errors import UserFacingError
from ingestion import extract_video_id
from youtube_meta import VideoInfo


def studio_deadline() -> float | None:
    """Absolute monotonic deadline for one Studio/research request (RAG_STUDIO_TIMEOUT_S, 0 = none)."""
    budget = env_float("RAG_STUDIO_TIMEOUT_S", 180.0)
    return time.monotonic() + budget if budget > 0 else None


class EmptyLibrary(UserFacingError):
    pass


class NotInLibrary(UserFacingError):
    pass


@dataclass
class ChatTurn:
    conversation_id: str
    answer: CorpusAnswer


class LibraryService:
    def __init__(self, db: DB, corpus: VideoCorpus, llm: Any = None) -> None:
        self.db = db
        self.corpus = corpus
        self._llm = llm                      # injectable for tests; None -> configured Gemini

    # ------------------------------------------------------------------ scope
    def video_ids(self, user_id: str) -> list[str]:
        return self.db.get_user_video_ids(user_id)

    def scope(self, user_id: str, requested: Sequence[str] | None = None) -> list[str]:
        """Authorised ids for this user, optionally narrowed. Never widened, never "all"."""
        owned = self.video_ids(user_id)
        if not requested:
            return owned
        return [v for v in dict.fromkeys(requested) if v in owned]

    def _require_owned(self, user_id: str, video_id: str) -> str:
        if not self.db.user_owns_video(user_id, video_id):
            raise NotInLibrary("That video is not in your library.")
        return video_id

    def _require_nonempty(self, user_id: str, requested: Sequence[str] | None) -> list[str]:
        if not self.video_ids(user_id):
            raise EmptyLibrary("Your library is empty. Add a YouTube video in the Library tab first.")
        ids = self.scope(user_id, requested)
        if not ids:
            raise NotInLibrary("None of the selected videos are in your library.")
        return ids

    # ------------------------------------------------------------------ library
    def add_video(self, user_id: str, url: str) -> dict:
        """Index a video and add it to this user's library. Nothing is stored if indexing fails."""
        try:
            video_id = extract_video_id((url or "").strip())
        except ValueError as exc:
            raise UserFacingError("That does not look like a YouTube link. Paste a URL such as "
                                  "https://www.youtube.com/watch?v=... or an 11-character video id.") from exc
        meta = self.corpus.ensure_loaded(video_id)          # raises UserFacingError on failure
        return self.db.add_user_video(user_id, video_id, meta.title, meta.duration_s, meta.url,
                                      meta.thumbnail_url, meta.channel)

    def remove_video(self, user_id: str, video_id: str) -> bool:
        """Remove this user's entry only. Shared in-memory index is freed when nobody owns it."""
        removed = self.db.remove_user_video(user_id, video_id)
        if removed and self.db.count_video_owners(video_id) == 0:
            self.corpus.unload_video(video_id)
        return removed

    def list_videos(self, user_id: str) -> list[dict]:
        rows = self.db.get_user_videos(user_id)
        for row in rows:
            row["indexed"] = self.corpus.is_loaded(row["video_id"])
        return rows

    def rehydrate(self, user_id: str, only: Sequence[str] | None = None) -> dict[str, str | None]:
        """Reload this user's videos into the corpus. Returns ``{video_id: None | error message}``."""
        status: dict[str, str | None] = {}
        for row in self.db.get_user_videos(user_id):
            vid = row["video_id"]
            if only is not None and vid not in only:
                continue
            if self.corpus.is_loaded(vid):
                status[vid] = None
                continue
            info = VideoInfo(vid, row.get("title") or f"YouTube video {vid}", row.get("channel", ""),
                             row.get("thumbnail_url", ""), True)
            try:
                self.corpus.ensure_loaded(vid, info=info)
                status[vid] = None
            except UserFacingError as exc:
                status[vid] = str(exc)
            except Exception as exc:  # noqa: BLE001
                print(f"[library] rehydrate {vid}: {type(exc).__name__}: {exc}", file=sys.stderr)
                status[vid] = "Could not rebuild this video's index."
        return status

    def _ready_ids(self, user_id: str, ids: Sequence[str]) -> list[str]:
        """Scope ids that are actually searchable now (rehydrating lazily)."""
        status = self.rehydrate(user_id, only=set(ids))
        ready = [v for v in ids if status.get(v, "missing") is None]
        if not ready:
            first = next((m for m in status.values() if m), "The selected videos could not be loaded.")
            raise UserFacingError(first)
        return ready

    # ------------------------------------------------------------------ chat
    def ask(self, user_id: str, question: str, conversation_id: str | None = None,
            requested_ids: Sequence[str] | None = None, history: Sequence[str] | None = None,
            **ask_kwargs) -> ChatTurn:
        ids = self._ready_ids(user_id, self._require_nonempty(user_id, requested_ids))

        if conversation_id is not None:
            conv = self.db.get_conversation(conversation_id, user_id)
            if conv is None:
                raise NotInLibrary("That conversation was not found.")
        answer = self.corpus.ask_corpus(question, video_ids=ids, history=history,
                                        session_id=user_id, **ask_kwargs)
        if conversation_id is None:
            conversation_id = self.db.create_conversation(user_id, ids, title=question[:60])["id"]
        self.db.append_message(conversation_id, user_id, "user", question)
        self.db.append_message(conversation_id, user_id, "assistant", answer.answer,
                               sources=[s.__dict__ for s in answer.sources])
        return ChatTurn(conversation_id, answer)

    def ask_escalating(self, user_id: str, question: str, conversation_id: str | None = None,
                       requested_ids: Sequence[str] | None = None, history: Sequence[str] | None = None,
                       allow_web: bool = True, allow_related: bool = True,
                       answerer: EscalatingAnswerer | None = None, **ask_kwargs) -> tuple[str, EscalatedAnswer]:
        """Answer from the selected videos, widening to the rest of the library, related videos and
        the web only when the narrower tier cannot support an answer. Scope rules are unchanged:
        tiers 1-2 only ever see this user's own videos."""
        library = self._require_nonempty(user_id, None)
        scope = self.scope(user_id, requested_ids) if requested_ids else library
        if requested_ids and not scope:
            raise NotInLibrary("None of the selected videos are in your library.")
        ready = set(self._ready_ids(user_id, library))
        if conversation_id is not None and self.db.get_conversation(conversation_id, user_id) is None:
            raise NotInLibrary("That conversation was not found.")
        if answerer is None:
            from agent_tools import web_search_results
            import youtube_search
            answerer = EscalatingAnswerer(
                self.corpus, llm=self._llm, web_search=web_search_results if allow_web else None,
                related_search=(youtube_search.search_videos
                                if allow_related and youtube_search.available() else None))
        result = answerer.answer(question, [v for v in scope if v in ready],
                                 [v for v in library if v in ready], history=history, **ask_kwargs)
        if conversation_id is None:
            conversation_id = self.db.create_conversation(user_id, list(scope), title=question[:60])["id"]
        self.db.append_message(conversation_id, user_id, "user", question)
        self.db.append_message(conversation_id, user_id, "assistant", result.answer,
                               sources=result.sources)
        return conversation_id, result

    def get_conversation(self, user_id: str, conversation_id: str) -> dict | None:
        return self.db.get_conversation(conversation_id, user_id)

    # ------------------------------------------------------------------ moments
    def search_moments(self, user_id: str, query: str, k: int = 10,
                       requested_ids: Sequence[str] | None = None):
        ids = self._ready_ids(user_id, self._require_nonempty(user_id, requested_ids))
        return self.corpus.search(query, k=k, video_ids=ids)

    def search_moments_text(self, user_id: str, query: str, k: int = 10,
                            requested_ids: Sequence[str] | None = None) -> str:
        ids = self._ready_ids(user_id, self._require_nonempty(user_id, requested_ids))
        return search_corpus_tool(self.corpus, query, k=k, video_ids=ids)

    # ------------------------------------------------------------------ studio
    def study_guide(self, user_id: str, video_id: str, refresh: bool = False) -> tuple[str, bool]:
        """Returns ``(markdown, from_cache)``. Failures raise; they are never cached."""
        self._require_owned(user_id, video_id)
        if not refresh and (cached := self.db.get_study_guide(user_id, video_id)):
            return cached, True
        self._ready_ids(user_id, [video_id])
        guide = generate_study_guide_tool(self.corpus, video_id, llm=self._llm,
                                          video_ids=self.video_ids(user_id),
                                          deadline=studio_deadline())
        self.db.save_study_guide(user_id, video_id, guide)
        return guide, False

    def quiz(self, user_id: str, video_id: str, topic: str = "", n: int = 5) -> list[QuizQuestion]:
        self._require_owned(user_id, video_id)
        self._ready_ids(user_id, [video_id])
        return generate_quiz(self.corpus, video_id, topic, n, llm=self._llm,
                             video_ids=self.video_ids(user_id), deadline=studio_deadline())

    def save_quiz(self, user_id: str, video_id: str, topic: str,
                  questions: Sequence[QuizQuestion]) -> str:
        self._require_owned(user_id, video_id)
        if not questions:
            raise UserFacingError("Generate a quiz first.")
        return self.db.save_quiz(user_id, video_id, topic, quiz_to_json(questions),
                                 total=len(questions))

    def compare(self, user_id: str, topic: str, video_a: str, video_b: str) -> str:
        for vid in (video_a, video_b):
            self._require_owned(user_id, vid)
        self._ready_ids(user_id, [video_a, video_b])
        return compare_videos_tool(self.corpus, topic, video_a, video_b, llm=self._llm,
                                   scope=self.video_ids(user_id), deadline=studio_deadline())

    # ------------------------------------------------------------------ learning artifacts
    def _title(self, video_id: str) -> str:
        meta = self.corpus.get_meta(video_id)
        return meta.title if meta else video_id

    def notes(self, user_id: str, video_id: str):
        """Timestamped notes for the whole video; saved to the user's history. Returns (Notes, id)."""
        from learning import generate_notes, notes_quality
        self._require_owned(user_id, video_id)
        self._ready_ids(user_id, [video_id])
        notes = generate_notes(self.corpus, video_id, llm=self._llm, title=self._title(video_id),
                               deadline=studio_deadline(), video_ids=self.video_ids(user_id))
        aid = self.db.save_artifact(user_id, video_id, "notes", notes.to_markdown(), notes_quality(notes))
        return notes, aid

    def lesson_plan(self, user_id: str, video_id: str):
        from learning import generate_lesson_plan, plan_quality
        self._require_owned(user_id, video_id)
        self._ready_ids(user_id, [video_id])
        plan = generate_lesson_plan(self.corpus, video_id, llm=self._llm, title=self._title(video_id),
                                    deadline=studio_deadline(), video_ids=self.video_ids(user_id))
        aid = self.db.save_artifact(user_id, video_id, "lesson_plan", plan.to_markdown(), plan_quality(plan))
        return plan, aid

    def flashcards(self, user_id: str, video_id: str):
        from learning import deck_quality, generate_flashcards
        self._require_owned(user_id, video_id)
        self._ready_ids(user_id, [video_id])
        deck = generate_flashcards(self.corpus, video_id, llm=self._llm, title=self._title(video_id),
                                   deadline=studio_deadline(), video_ids=self.video_ids(user_id))
        meta = {**deck_quality(deck), "anki_tsv": deck.to_anki_tsv()}
        aid = self.db.save_artifact(user_id, video_id, "flashcards", deck.to_markdown(), meta)
        return deck, aid

    # ------------------------------------------------------------------ research
    def research(self, user_id: str, question: str, use_web: bool = True, use_arxiv: bool = True,
                 config: AgentConfig | None = None) -> tuple[AgentResult, str]:
        ids = self.video_ids(user_id)
        if ids:
            self.rehydrate(user_id)
        cfg = config or AgentConfig(enable_web_search=use_web, enable_arxiv=use_arxiv, verbose=False)
        agent = LearningAgent(self.corpus, cfg, llm=self._llm, allowed_video_ids=ids)
        result = agent.run(question)
        research_id = self.db.save_research(
            user_id, question, result.answer, result.sources,
            [{"tool": tc.tool_name, "args": tc.args, "ok": tc.ok} for tc in result.tool_calls],
            result.total_latency_s, result.cost_usd)
        return result, research_id
