"""The importable RAG pipeline.

Now supports:
  - multiple chunk strategies (time_window/semantic/sentence/recursive)
  - parent/child retrieval (expand parents before generation)
  - hybrid search + RRF + optional cross-encoder rerank
  - MMR diversification
  - timestamp-aware context formatting and [mm:ss] citation instructions
  - query rewriting for follow-ups
  - CRAG-style chunk grading + one retry on weak retrieval
  - Self-RAG style groundedness check with strict regeneration/abstention
"""
from __future__ import annotations

import os
import re
import time
import uuid
from dataclasses import dataclass, field
from typing import Optional

from dotenv import load_dotenv

load_dotenv()

from budget import BudgetExceeded, RuntimeBudget, fit_docs_to_budget
from citations import strip_invalid_markers, validate_citations
from ingestion import extract_video_id, get_transcript
from prompts import build_prompt
from retriever import CrossEncoderReranker, HybridRetriever, get_retriever
from splitting import build_parent_child_chunks, split_documents
from vectorstore import collection_name_for, create_vectorstore

PRICE_PER_M_TOKENS = {
    "gemini-3.1-flash-lite": (0.075, 0.30),
    "gemini-3-flash-preview": (0.15, 0.60),
    "gemini-2.5-flash": (0.30, 2.50),
    "gemini-flash-latest": (0.15, 0.60),
    "gemini-1.5-flash": (0.15, 0.60),
}

TS_RE = re.compile(r"\[([0-5]?\d):([0-5]\d)\]")


@dataclass
class RagConfig:
    video_url: str
    chunk_size: int = 500
    chunk_overlap: int = 100
    strategy: str = "time_window"
    k: int = 4
    fetch_k: int = 20
    retrieval_mode: str = "hybrid"  # dense|bm25|hybrid|hybrid_rerank|mmr
    expand_parents: bool = True
    parent_size: int = 1500
    max_seconds: float = 60.0
    use_parent_child: bool = True
    mmr: bool = False
    # Adaptive parent selection: keep only score-close parents instead of always filling k.
    # Applies only when expand_parents=True and rerank is actually active.
    adaptive_context: bool = True
    adaptive_margin: float = 5.0
    adaptive_parent_pool: int = 12
    adaptive_candidates: int = 0        # 0 -> max(4*k, 12) reranked child candidates
    parent_window_chars: int = 700
    parent_window_stride: int = 350
    # Agentic/extractive loops are opt-in: they add LLM calls, latency and cost.
    query_rewrite: bool = False
    crag_grade: bool = False
    self_rag_verify: bool = False
    rerank: bool = False
    prompt_version: str = "v2"
    gen_model: str = field(default_factory=lambda: os.getenv("GEN_MODEL", "gemini-3.1-flash-lite"))
    persist_directory: Optional[str] = "./chroma_db"
    # Serving limits. `max_seconds` above is the chunk window; this is the request budget.
    request_timeout_s: float = 180.0
    max_context_chars: int = 24_000
    max_output_tokens: int = 800
    strict_rerank: bool = False
    citation_policy: str = "strip_invalid"   # report | strip_invalid | off
    citation_tolerance_s: float = 5.0

    def __post_init__(self):
        if self.citation_policy not in ("report", "strip_invalid", "off"):
            raise ValueError(
                f"citation_policy must be report|strip_invalid|off, got {self.citation_policy!r}"
            )
        if self.request_timeout_s is not None and self.request_timeout_s < 0:
            raise ValueError("request_timeout_s must be >= 0 (0 disables the deadline)")
        if self.adaptive_margin < 0:
            raise ValueError("adaptive_margin must be >= 0")
        if self.adaptive_parent_pool <= 0:
            raise ValueError("adaptive_parent_pool must be > 0")
        if self.adaptive_candidates < 0:
            raise ValueError("adaptive_candidates must be >= 0 (0 = max(4*k, 12))")
        if self.parent_window_chars <= 0:
            raise ValueError("parent_window_chars must be > 0")
        if not 0 < self.parent_window_stride <= self.parent_window_chars:
            raise ValueError("parent_window_stride must be in (0, parent_window_chars]")

    def label(self) -> str:
        return f"{self.strategy}_cs{self.chunk_size}_k{self.k}_{self.retrieval_mode}_{self.prompt_version}"


@dataclass
class GenOut:
    text: str
    input_tokens: int = 0
    output_tokens: int = 0
    docs: list = field(default_factory=list)      # docs actually sent (after context budget)
    context_chars: int = 0
    context_truncated: bool = False


@dataclass
class RagResult:
    question: str
    answer: str
    docs: list
    latency_s: float
    retrieve_s: float
    input_tokens: int
    output_tokens: int
    cost_usd: float
    config: str
    interaction_id: Optional[str] = None
    request_id: str = ""
    prompt_version: str = ""
    timings: dict = field(default_factory=dict)
    citations: Optional[dict] = None
    rerank_requested: bool = False
    rerank_active: bool = False
    retrieval_degraded: bool = False
    context_chars: int = 0
    context_truncated: bool = False


def _text(content) -> str:
    from llm import message_text
    return message_text(content)


def rewrite_followup(question: str, history: list[str] | None, tracker) -> str:
    """Turn a follow-up into a standalone search query (shared by single- and multi-video chat).

    Standalone questions are returned untouched: rewriting them dropped entities in testing.
    """
    if not history:
        return question
    recent = "\n".join(history[-4:])
    prompt = f"""Rewrite the follow-up question into one standalone search query for a YouTube transcript.
Keep names, numbers, dates and technical terms exactly as written. Do not answer the question.
Return only the query, no prefix.

Conversation so far:
{recent}

Follow-up: {question}
Search query:"""
    q = tracker.text(prompt)
    q = re.sub(r"^\s*(search\s+query|query|standalone\s+question)\s*:\s*", "", q, flags=re.I)
    return q.strip().strip('"') or question


class _LLMCall:
    """Tracks token usage across a small number of calls (rewrite/grade/verify)."""

    def __init__(self, llm, deadline: float | None = None):
        self.llm = llm
        self.deadline = deadline
        self.in_tok = 0
        self.out_tok = 0

    def invoke(self, prompt):
        from llm import invoke_with_retry
        resp = invoke_with_retry(self.llm, prompt, deadline=self.deadline)
        usage = getattr(resp, "usage_metadata", None) or {}
        self.in_tok += int(usage.get("input_tokens", 0) or 0)
        self.out_tok += int(usage.get("output_tokens", 0) or 0)
        return resp

    def text(self, prompt) -> str:
        return _text(self.invoke(prompt).content).strip()


class YouTubeRAG:
    def __init__(self, cfg: RagConfig, embeddings=None, llm=None):
        self.cfg = cfg
        # Validate rerank intent before doing any expensive ingestion/index work.
        use_rerank = cfg.rerank or cfg.retrieval_mode == "hybrid_rerank"
        if cfg.strict_rerank and not use_rerank:
            raise ValueError("strict_rerank=True requires rerank=True or retrieval_mode='hybrid_rerank'")
        self._llm = llm
        self.video_id = extract_video_id(cfg.video_url)
        self.doc = get_transcript(cfg.video_url)[0]

        if cfg.use_parent_child:
            self.children, self.parents_list = build_parent_child_chunks(
                [self.doc], child_size=cfg.chunk_size, child_overlap=cfg.chunk_overlap,
                parent_size=cfg.parent_size, strategy=cfg.strategy, embedding=embeddings,
                max_seconds=cfg.max_seconds,
            )
            self.chunks = self.children
            self.parents = {c.metadata["parent_id"]: c for c in self.parents_list
                            if "parent_id" in c.metadata}
        else:
            self.chunks = split_documents([self.doc], chunk_size=cfg.chunk_size,
                                          chunk_overlap=cfg.chunk_overlap,
                                          strategy=cfg.strategy, embedding=embeddings,
                                          max_seconds=cfg.max_seconds)
            self.parents_list, self.parents = [], {}

        emb = embeddings
        if emb is None:
            from embeddings import embeddings as emb  # lazy
        self._embedding = emb
        cname = collection_name_for(self.video_id, cfg.strategy, cfg.chunk_size,
                                    cfg.chunk_overlap, emb, cfg.parent_size if cfg.use_parent_child else None)
        self.vs = create_vectorstore(self.chunks, collection_name=cname,
                                     persist_directory=cfg.persist_directory, embedding=emb)

        # `rerank=True` alone is enough; asking for hybrid_rerank also implies it.
        reranker = CrossEncoderReranker() if use_rerank else None
        self.retriever = HybridRetriever(self.vs, self.chunks, k=cfg.k, fetch_k=cfg.fetch_k,
                                         mode=cfg.retrieval_mode, parents=self.parents,
                                         expand_parents=cfg.expand_parents, reranker=reranker,
                                         mmr=cfg.mmr, adaptive_context=cfg.adaptive_context,
                                         adaptive_margin=cfg.adaptive_margin,
                                         adaptive_parent_pool=cfg.adaptive_parent_pool,
                                         adaptive_candidates=cfg.adaptive_candidates,
                                         parent_window_chars=cfg.parent_window_chars,
                                         parent_window_stride=cfg.parent_window_stride)
        if cfg.strict_rerank:
            # Fail at construction, not silently at query time with hybrid-only results.
            if not self.retriever.reranker.ensure_loaded():
                raise RuntimeError(
                    f"strict_rerank=True but reranker {self.retriever.reranker.model_name!r} "
                    f"could not load: {self.retriever.reranker.error}"
                )

    @property
    def llm(self):
        if self._llm is None:
            from llm import get_llm
            timeout = self.cfg.request_timeout_s or None
            self._llm = get_llm(self.cfg.gen_model,
                                max_output_tokens=self.cfg.max_output_tokens,
                                timeout=timeout)
        return self._llm

    def _tracker(self, deadline: float | None = None):
        return _LLMCall(self.llm, deadline=deadline)

    def rewrite_query(self, question: str, tracker: _LLMCall, history: list[str] | None = None) -> str:
        # Standalone questions are already good search queries. Rewriting them can drop
        # numbers/entities, so only rewrite when there is conversation history (a follow-up).
        if not self.cfg.query_rewrite or not history:
            return question
        return rewrite_followup(question, history, tracker)

    def retrieve(self, question: str, k: Optional[int] = None, expand_parents: Optional[bool] = None):
        if hasattr(self.retriever, "search"):
            return self.retriever.search(question, k=k or self.cfg.k, expand_parents=expand_parents)
        return get_retriever(self.vs, k or self.cfg.k).invoke(question)

    def grade_chunks(self, question: str, docs: list, tracker: _LLMCall) -> tuple[list, bool]:
        if not self.cfg.crag_grade or not docs:
            return docs, True
        excerpts = "\n\n".join(f"[{i}] {d.page_content[:600]}" for i, d in enumerate(docs, 1))
        prompt = f"""You are a strict retrieval grader (CRAG). For each excerpt decide if it contains
specific information needed to answer the QUESTION. Return one line per excerpt: "1: yes" or "1: no".

QUESTION: {question}

EXCERPTS:
{excerpts}"""
        out = tracker.text(prompt)
        keep = []
        for line in out.splitlines():
            m = re.match(r"(\d+)\s*:\s*(yes|no)", line.strip().lower())
            if not m:
                continue
            idx = int(m.group(1)) - 1
            if 0 <= idx < len(docs) and m.group(2) == "yes":
                docs[idx].metadata["crag_relevant"] = True
                keep.append(docs[idx])
        # Never let a noisy grader remove the top-ranked chunk or most of the context.
        # CRAG is a safety signal, not a hard filter: if it disagrees with the ranker we keep
        # the original ranked list and let generation + verification decide.
        if docs[0] not in keep or len(keep) < max(2, len(docs) // 2):
            return docs, False
        return keep, True

    def generate(self, question: str, docs, prompt_version: Optional[str] = None,
                 tracker: _LLMCall | None = None) -> GenOut:
        used, chars, truncated = fit_docs_to_budget(docs, self.cfg.max_context_chars)
        prompt = build_prompt(question, used, prompt_version or self.cfg.prompt_version)
        if isinstance(tracker, _LLMCall):
            resp = tracker.invoke(prompt)          # tracker already accumulates usage
            return GenOut(_text(resp.content).strip(), 0, 0, used, chars, truncated)
        from llm import invoke_with_retry
        resp = invoke_with_retry(self.llm, prompt)
        usage = getattr(resp, "usage_metadata", None) or {}
        return GenOut(_text(resp.content).strip(),
                      int(usage.get("input_tokens", 0) or 0),
                      int(usage.get("output_tokens", 0) or 0),
                      used, chars, truncated)

    def verify_grounded(self, question: str, answer: str, docs: list, tracker: _LLMCall) -> tuple[str, bool]:
        if not self.cfg.self_rag_verify:
            return answer, True
        excerpts = "\n\n".join(f"[{i}] {d.page_content}" for i, d in enumerate(docs, 1))
        prompt = f"""You are a groundedness checker (Self-RAG). Check if EVERY factual claim in the ANSWER
is supported by the EXCERPTS. Do not use outside knowledge.
Reply in this exact format:
SUPPORTED: yes|no
MISSING: <brief reason or none>
REGENERATE_STRICTLY: <a short answer that uses ONLY the excerpts and cites [n], or EXACTLY "I don't know based on the video." if unsupported>

EXCERPTS:
{excerpts}

QUESTION: {question}

ANSWER:
{answer}"""
        out = tracker.text(prompt)
        supported = bool(re.search(r"SUPPORTED:\s*yes", out, re.I))
        regen = None
        m = re.search(r"REGENERATE_STRICTLY:\s*(.+?)(?:\n[A-Z]+:|$)", out, re.S | re.I)
        if m:
            regen = m.group(1).strip().strip('"')
        if supported:
            return answer, True
        if regen and regen.lower() != "none":
            return regen, False
        return "I don't know based on the video.", False

    def cost(self, in_tok: int, out_tok: int) -> float:
        p_in, p_out = PRICE_PER_M_TOKENS.get(self.cfg.gen_model, (0.0, 0.0))
        return (in_tok * p_in + out_tok * p_out) / 1_000_000

    def ask(self, question: str, history: list[str] | None = None) -> RagResult:
        request_id = uuid.uuid4().hex[:12]
        budget = RuntimeBudget(max_seconds=self.cfg.request_timeout_s,
                               max_context_chars=self.cfg.max_context_chars,
                               max_output_tokens=self.cfg.max_output_tokens)
        t0 = time.perf_counter()
        budget.check("query_rewrite")
        tracker = self._tracker(deadline=budget.deadline)
        q = self.rewrite_query(question, tracker, history=history)
        t1 = time.perf_counter()
        budget.check("retrieval")
        docs = self.retrieve(q)
        t2 = time.perf_counter()
        budget.check("chunk_grading")
        docs, enough = self.grade_chunks(q, docs, tracker)
        if not enough and self.cfg.crag_grade:
            # CRAG: retrieval seems weak -> try a more specific query, then UNION the results.
            q2 = tracker.text(f"""Make this query more specific for transcript keyword search.
Use exact entities/numbers. Do not answer. Return only the query.

Original: {question}
Specific search query:""").strip().strip('"') or q
            q2 = re.sub(r"^\s*(search\s+query|query)\s*:\s*", "", q2, flags=re.I)
            if q2 != q:
                seen = {d.metadata.get("parent_id") or d.metadata.get("chunk_id"): d for d in docs}
                for d in self.retrieve(q2):
                    key = d.metadata.get("parent_id") or d.metadata.get("chunk_id")
                    seen.setdefault(key, d)
                docs = list(seen.values())[:max(self.cfg.k, len(docs))]
        t3 = time.perf_counter()
        budget.check("generation")
        gen = self.generate(question, docs, tracker=tracker)
        answer = gen.text
        used_docs = gen.docs or docs
        t4 = time.perf_counter()
        if self.cfg.self_rag_verify:
            # M1: only gate on the deadline when verification will actually spend more time.
            # A finished answer must not be discarded just because generation used the budget.
            budget.check("verification")
        answer, _ = self.verify_grounded(question, answer, used_docs, tracker)
        t5 = time.perf_counter()

        citations = None
        if self.cfg.citation_policy != "off":
            report = validate_citations(answer, used_docs, self.cfg.citation_tolerance_s)
            if self.cfg.citation_policy == "strip_invalid" and report.invalid_markers:
                answer, removed = strip_invalid_markers(answer, report)
                report = validate_citations(answer, used_docs, self.cfg.citation_tolerance_s)
                report.stripped = removed
            citations = report.as_dict()

        rerank_requested = self.cfg.rerank or self.cfg.retrieval_mode == "hybrid_rerank"
        res = RagResult(
            question=question, answer=answer, docs=used_docs,
            latency_s=t5 - t0, retrieve_s=t2 - t1,
            input_tokens=tracker.in_tok, output_tokens=tracker.out_tok,
            cost_usd=self.cost(tracker.in_tok, tracker.out_tok), config=self.cfg.label(),
            request_id=request_id, prompt_version=self.cfg.prompt_version,
            timings={"rewrite_s": t1 - t0, "retrieve_s": t2 - t1, "grade_s": t3 - t2,
                     "generate_s": t4 - t3, "verify_s": t5 - t4, "total_s": t5 - t0},
            citations=citations,
            rerank_requested=rerank_requested,
            rerank_active=bool(getattr(self.retriever, "rerank_active", False)),
            retrieval_degraded=bool(getattr(self.retriever, "last_degraded", False)),
            context_chars=gen.context_chars,
            context_truncated=gen.context_truncated,
        )
        if os.getenv("RAG_LOG", "0") == "1":
            from monitor import log_interaction
            res.interaction_id = log_interaction(res)
        return res
