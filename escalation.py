"""Escalating answers: widen the search only as far as the evidence requires.

    tier "video"    the videos the user is looking at (their scope)
    tier "library"  the rest of the user's library          ("both" = scope + another video)
    tier "related"  related YouTube videos (optional, needs YOUTUBE_API_KEY)
    tier "web"      open web search
    tier "none"     nothing supported an answer -> honest "not found"

A tier is accepted only when its answer is *supported*: not an abstention and at least one valid
citation marker pointing at a retrieved excerpt. Every source carries the tier it came from, so the
UI can say "from this video" vs "from the web" instead of blending sources.

This module owns the routing only; retrieval, prompting, citation validation and budgets are the
shared RAG core's (``VideoCorpus.ask_corpus``) plus a small web-answer step.
"""
from __future__ import annotations

import re
import sys
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Callable, Sequence

from langchain_core.documents import Document

from budget import RuntimeBudget, fit_docs_to_budget
from citations import strip_invalid_markers, validate_citations
from llm import get_llm, message_text
from prompts import NOT_FOUND, build_web_prompt
from rag_pipeline import PRICE_PER_M_TOKENS, _LLMCall

TIERS = ("video", "library", "related", "web")

# Questions that are inherently about several videos skip the single-scope tier: a partial answer
# from one video would otherwise be "supported" and stop the escalation too early.
_MULTI_VIDEO_RE = re.compile(
    r"\b(both|each (video|interview|of)|compare|comparison|differ|difference|agree|disagree|"
    r"which of my videos|my (other )?videos|across (my|the) videos|the two (videos|interviews)|"
    r"similar|the same|versus|vs\.?)\b", re.I)


def is_multi_video_question(question: str) -> bool:
    return bool(_MULTI_VIDEO_RE.search(question or ""))


@dataclass
class TierAttempt:
    tier: str
    status: str                   # answered | not_supported | skipped | error
    detail: str = ""
    latency_s: float = 0.0
    sources: int = 0


@dataclass
class EscalatedAnswer:
    question: str
    answer: str
    tier: str                                   # video | library | both | related | web | none
    sources: list[dict] = field(default_factory=list)    # each has n, kind, tier, title, url, ...
    citations: dict | None = None
    attempts: list[TierAttempt] = field(default_factory=list)
    latency_s: float = 0.0
    input_tokens: int = 0
    output_tokens: int = 0
    cost_usd: float = 0.0
    request_id: str = ""

    @property
    def found(self) -> bool:
        return self.tier != "none"


def supported(answer_text: str, citations: dict | None) -> bool:
    c = citations or {}
    if c.get("abstained") or "i don't know based on the video" in (answer_text or "").lower():
        return False
    return bool(c.get("markers")) and not c.get("invalid_markers")


def _video_sources(corpus_answer, tier_of: Callable[[str], str]) -> list[dict]:
    out = []
    for s in corpus_answer.sources:
        out.append({"n": s.n, "kind": "video", "tier": tier_of(s.video_id), "video_id": s.video_id,
                    "title": s.title, "start_s": s.start_s, "end_s": s.end_s, "url": s.url,
                    "excerpt": s.excerpt})
    return out


class EscalatingAnswerer:
    def __init__(self, corpus, *, llm: Any = None,
                 web_search: Callable[[str, int], list[dict]] | None = None,
                 related_search: Callable[[str, int, set], list] | None = None,
                 enable_web: bool = True, enable_related: bool = True,
                 max_related: int = 2, web_results: int = 5) -> None:
        self.corpus = corpus
        self._llm = llm
        self.web_search = web_search
        self.related_search = related_search
        self.enable_web = enable_web
        self.enable_related = enable_related
        self.max_related = max_related
        self.web_results = web_results

    # ------------------------------------------------------------------ tiers
    def _ask_videos(self, question, ids, history, **kw):
        # Per-video "balanced" retrieval is available (corpus.ask_corpus(balanced=True)) but OFF:
        # on the multi-video eval it did not improve comparison questions (x04/x05 unchanged,
        # overall evidence_recall@6 0.843 -> 0.815), so the measured global ranking stays default.
        return self.corpus.ask_corpus(question, video_ids=list(ids), history=history, **kw)

    def _web_answer(self, question: str, budget_s: float):
        results = self.web_search(question, self.web_results) if self.web_search else []
        docs = [Document(page_content=r["snippet"], metadata={"title": r["title"], "url": r["url"]})
                for r in results if r.get("snippet")]
        if not docs:
            return None, [], {"abstained": True, "markers": [], "invalid_markers": []}, (0, 0)
        docs, _, _ = fit_docs_to_budget(docs, 6000)
        budget = RuntimeBudget(max_seconds=budget_s)
        llm = self._llm or get_llm(max_output_tokens=500, timeout=budget_s or None)
        tracker = _LLMCall(llm, deadline=budget.deadline)
        text = message_text(tracker.invoke(build_web_prompt(question, docs))).strip()
        report = validate_citations(text, docs)
        if report.invalid_markers:
            text, removed = strip_invalid_markers(text, report)
            report = validate_citations(text, docs)
            report.stripped = removed
        sources = [{"n": i, "kind": "web", "tier": "web", "title": d.metadata["title"],
                    "url": d.metadata["url"], "excerpt": d.page_content}
                   for i, d in enumerate(docs, 1)]
        return text, sources, report.as_dict(), (tracker.in_tok, tracker.out_tok)

    # ------------------------------------------------------------------ main
    def answer(self, question: str, scope_ids: Sequence[str], library_ids: Sequence[str],
               history: Sequence[str] | None = None, request_timeout_s: float = 60.0,
               **ask_kwargs) -> EscalatedAnswer:
        t0 = time.perf_counter()
        scope = [v for v in dict.fromkeys(scope_ids)]
        library = [v for v in dict.fromkeys(library_ids)]
        others = [v for v in library if v not in scope]
        attempts: list[TierAttempt] = []
        tokens = [0, 0]
        result = EscalatedAnswer(question=question, answer=NOT_FOUND, tier="none",
                                 request_id=uuid.uuid4().hex[:12])

        def tier_of(video_id: str) -> str:
            return "video" if video_id in scope else ("library" if video_id in library else "related")

        def take(ans, tier_label, extra_sources=None):
            result.answer = ans.answer
            result.citations = ans.citations
            result.sources = extra_sources or _video_sources(ans, tier_of)
            cited = {result.sources[n - 1]["tier"] for n in (ans.citations or {}).get("markers", [])
                     if 1 <= n <= len(result.sources)}
            if tier_label == "library" and cited == {"video"}:
                tier_label = "video"
            elif tier_label == "library" and "video" in cited and "library" in cited:
                tier_label = "both"
            result.tier = tier_label

        def run_videos(tier_name, ids):
            started = time.perf_counter()
            try:
                ans = self._ask_videos(question, ids, history, request_timeout_s=request_timeout_s,
                                       **ask_kwargs)
            except Exception as exc:  # noqa: BLE001 - recorded, then we escalate
                attempts.append(TierAttempt(tier_name, "error", type(exc).__name__,
                                            time.perf_counter() - started))
                print(f"[escalation] {tier_name} failed: {type(exc).__name__}: {exc}", file=sys.stderr)
                return None
            tokens[0] += ans.input_tokens
            tokens[1] += ans.output_tokens
            ok = supported(ans.answer, ans.citations)
            attempts.append(TierAttempt(tier_name, "answered" if ok else "not_supported", "",
                                        time.perf_counter() - started, len(ans.sources)))
            return ans if ok else None

        # 1. the user's scope (skipped for questions that are inherently multi-video)
        multi = is_multi_video_question(question) and bool(others)
        if scope and not multi:
            ans = run_videos("video", scope)
            if ans:
                take(ans, "video")
                return self._finish(result, attempts, tokens, t0)
        elif multi:
            attempts.append(TierAttempt("video", "skipped", "multi-video question"))

        # 2. the whole library (scope + the user's other videos)
        if others:
            ans = run_videos("library", scope + others)
            if ans:
                take(ans, "library")
                return self._finish(result, attempts, tokens, t0)
        else:
            attempts.append(TierAttempt("library", "skipped", "no other videos in library"))

        # 3. related YouTube videos
        if self.enable_related and self.related_search is not None:
            started = time.perf_counter()
            try:
                found = self.related_search(question, self.max_related, set(library))
                ids = []
                for v in found:
                    vid = getattr(v, "video_id", v)
                    try:
                        self.corpus.ensure_loaded(vid)
                        ids.append(vid)
                    except Exception as exc:  # noqa: BLE001 - e.g. no captions; try the next one
                        print(f"[escalation] related {vid} unusable: {exc}", file=sys.stderr)
                if ids:
                    ans = run_videos("related", ids)
                    if ans:
                        take(ans, "related")
                        return self._finish(result, attempts, tokens, t0)
                else:
                    attempts.append(TierAttempt("related", "not_supported", "no usable related videos",
                                                time.perf_counter() - started))
            except Exception as exc:  # noqa: BLE001
                attempts.append(TierAttempt("related", "error", str(exc)[:120], time.perf_counter() - started))
        else:
            attempts.append(TierAttempt("related", "skipped", "no YouTube API key / disabled"))

        # 4. web
        if self.enable_web and self.web_search is not None:
            started = time.perf_counter()
            try:
                text, sources, cites, (i, o) = self._web_answer(question, request_timeout_s)
                tokens[0] += i
                tokens[1] += o
                ok = text is not None and supported(text, cites)
                attempts.append(TierAttempt("web", "answered" if ok else "not_supported", "",
                                            time.perf_counter() - started, len(sources)))
                if ok:
                    result.answer, result.sources, result.citations, result.tier = text, sources, cites, "web"
                    return self._finish(result, attempts, tokens, t0)
            except Exception as exc:  # noqa: BLE001
                attempts.append(TierAttempt("web", "error", type(exc).__name__, time.perf_counter() - started))
                print(f"[escalation] web failed: {type(exc).__name__}: {exc}", file=sys.stderr)
        else:
            attempts.append(TierAttempt("web", "skipped", "web search disabled"))

        result.citations = {"abstained": True, "markers": [], "invalid_markers": []}
        return self._finish(result, attempts, tokens, t0)

    def _finish(self, result, attempts, tokens, t0):
        result.attempts = attempts
        result.latency_s = time.perf_counter() - t0
        result.input_tokens, result.output_tokens = tokens
        model = getattr(self.corpus, "_gen_model", "")
        p_in, p_out = PRICE_PER_M_TOKENS.get(model, (0.0, 0.0))
        result.cost_usd = (tokens[0] * p_in + tokens[1] * p_out) / 1_000_000
        return result


TIER_LABELS = {"video": "this video", "library": "another video in your library",
               "both": "this video and another in your library", "related": "a related YouTube video",
               "web": "the web", "none": "nowhere"}
