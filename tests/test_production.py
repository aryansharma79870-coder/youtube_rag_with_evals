"""Production-readiness slice: request budget, citations, fail-loud rerank, redacted logging.

All offline. These are serving guarantees, not eval quality metrics.
"""
import json
import sys
import time
import types
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import budget as B
import monitor
from budget import BudgetExceeded, RuntimeBudget, fit_docs_to_budget
from citations import strip_invalid_markers, validate_citations
from evals import level4_online as L4
from rag_pipeline import RagConfig, YouTubeRAG, _LLMCall
from retriever import CrossEncoderReranker, HybridRetriever
from tests.fakes import FakeJudge, FakeLLM, HashEmbeddings

URL = "https://www.youtube.com/watch?v=C0gErQtnNFE"


# ---------------------------------------------------------------- runtime budget

def test_budget_deadline_and_cooperative_checks(monkeypatch):
    now = [100.0]
    monkeypatch.setattr(B.time, "monotonic", lambda: now[0])
    b = RuntimeBudget(max_seconds=10, started_at=100.0)
    assert b.remaining_s() == 10
    assert b.can_sleep(9)
    assert not b.can_sleep(11)
    now[0] = 110.5
    with pytest.raises(BudgetExceeded) as err:
        b.check("retrieval")
    assert err.value.stage == "retrieval"


def test_budget_zero_disables_deadline(monkeypatch):
    monkeypatch.setattr(B.time, "monotonic", lambda: 999.0)
    b = RuntimeBudget(max_seconds=0, started_at=0.0)
    assert b.deadline is None
    assert b.remaining_s() == float("inf")
    b.check("anything")                     # must not raise


def test_fit_docs_keeps_ranked_docs_that_fit():
    docs = [Document("aaaa"), Document("bbbb"), Document("cccc")]
    kept, used, truncated = fit_docs_to_budget(docs, 9)
    assert [d.page_content for d in kept] == ["aaaa", "bbbb"]
    assert used == 8 and truncated
    assert docs[2].page_content == "cccc"          # originals untouched


def test_fit_docs_truncates_one_oversized_doc_instead_of_dropping_all():
    kept, used, truncated = fit_docs_to_budget([Document("x" * 20)], 5)
    assert len(kept) == 1 and kept[0].page_content == "xxxxx"
    assert used == 5 and truncated


def test_fit_docs_without_limit_is_a_noop():
    docs = [Document("a"), Document("b")]
    kept, used, truncated = fit_docs_to_budget(docs, None)
    assert kept == docs and used == 2 and not truncated


def test_invoke_with_retry_refuses_a_sleep_that_would_pass_the_deadline():
    from llm import invoke_with_retry

    class RateLimited:
        def invoke(self, prompt):
            raise RuntimeError("429 rate limit")

    started = time.monotonic()
    with pytest.raises(BudgetExceeded):
        invoke_with_retry(RateLimited(), "p", retries=3, verbose=False,
                          deadline=started + 0.5)
    assert time.monotonic() - started < 0.5      # failed fast instead of sleeping 2s


def test_tracker_passes_deadline_to_the_retry_wrapper(monkeypatch):
    seen = {}

    def fake_invoke(llm, prompt, retries=6, verbose=True, deadline=None):
        seen["deadline"] = deadline
        return SimpleNamespace(content="ok", usage_metadata={})

    monkeypatch.setattr("llm.invoke_with_retry", fake_invoke)
    _LLMCall(object(), deadline=123.0).invoke("p")
    assert seen["deadline"] == 123.0


# ---------------------------------------------------------------- citations

DOCS = [
    Document(page_content="AlphaTensor text", metadata={"start_s": 10.0, "end_s": 40.0}),
    Document(page_content="AlphaFold text", metadata={"start_s": 50.0, "end_s": 90.0}),
]


def test_citations_flag_out_of_range_markers_and_timestamps():
    report = validate_citations(
        "AlphaTensor is here [1] at [00:20]. Other [3] at [02:00].", DOCS
    )
    assert report.markers == [1, 3]
    assert report.invalid_markers == [3]
    assert report.timestamps == ["00:20", "02:00"]
    assert report.invalid_timestamps == ["02:00"]
    assert report.timestamps_checked and not report.ok
    assert report.coverage == 1.0


def test_citation_timestamp_tolerance_accepts_a_nearby_stamp():
    report = validate_citations("It happens at [00:45].", DOCS, tolerance_s=5.0)
    assert report.invalid_timestamps == []      # 45s is 5s past the 40s chunk end


def test_citation_abstention_is_not_penalised_for_missing_markers():
    report = validate_citations("I don't know based on the video.", DOCS)
    assert report.abstained and report.coverage is None


def test_strip_invalid_markers_keeps_valid_ones_and_cleans_spacing():
    report = validate_citations("Answer [1] and [9].", DOCS)
    answer, stripped = strip_invalid_markers("Answer [1] and [9].", report)
    assert answer == "Answer [1] and."
    assert stripped == 1


# ---------------------------------------------------------------- rerank visibility

class StubVS:
    """Chroma-like: best first, ascending distance."""

    def __init__(self, docs, order):
        self.docs, self.order = docs, order

    def similarity_search_with_score(self, query, k):
        return [(self.docs[i], float(i)) for i in self.order[:k]]


CHUNKS = [
    Document("AlphaTensor discovers matrix multiplication algorithms.", metadata={"chunk_id": "c0"}),
    Document("Demis talks about protein folding.", metadata={"chunk_id": "c1"}),
    Document("SynthID watermarks generated images.", metadata={"chunk_id": "c2"}),
    Document("Monte Carlo tree search powered AlphaGo.", metadata={"chunk_id": "c3"}),
]


class GoodReranker:
    model_name, error, active = "good", None, True

    def ensure_loaded(self):
        return True

    def rerank(self, query, docs, top_k):
        for d in docs:
            d.metadata["rerank_score"] = 1.0
        return docs[:top_k]


class BrokenReranker:
    model_name, error, active = "broken", "offline", False

    def ensure_loaded(self):
        return False

    def rerank(self, query, docs, top_k):
        return docs[:top_k]


def test_rerank_active_reports_a_real_reranker():
    retriever = HybridRetriever(StubVS(CHUNKS, [1, 2, 3, 0]), CHUNKS, k=2, fetch_k=4,
                                mode="hybrid_rerank", reranker=GoodReranker())
    out = retriever.search("AlphaTensor matrix multiplication", expand_parents=False)
    assert retriever.rerank_active and not retriever.last_degraded
    assert all("rerank_score" in d.metadata for d in out)


def test_rerank_failure_is_recorded_instead_of_silent():
    retriever = HybridRetriever(StubVS(CHUNKS, [1, 2, 3, 0]), CHUNKS, k=2, fetch_k=4,
                                mode="hybrid_rerank", reranker=BrokenReranker())
    out = retriever.search("AlphaTensor matrix multiplication", expand_parents=False)
    assert not retriever.rerank_active
    assert retriever.last_degraded
    assert out                                           # still returns fused results


def test_cross_encoder_status_when_model_cannot_load(monkeypatch):
    mod = types.ModuleType("sentence_transformers")

    class Offline:
        def __init__(self, name):
            raise OSError("no network")

    mod.CrossEncoder = Offline
    monkeypatch.setitem(sys.modules, "sentence_transformers", mod)
    reranker = CrossEncoderReranker()
    assert reranker.ensure_loaded() is False
    assert reranker.status == "unavailable" and reranker.error
    assert reranker.rerank("q", CHUNKS[:2], 2) == CHUNKS[:2]


def test_strict_rerank_requires_rerank_enabled():
    with pytest.raises(ValueError, match="strict_rerank"):
        YouTubeRAG(RagConfig(video_url=URL, persist_directory=None, strict_rerank=True))


def test_strict_rerank_fails_at_startup_when_model_is_missing(monkeypatch):
    monkeypatch.setattr("rag_pipeline.CrossEncoderReranker", lambda: BrokenReranker())
    with pytest.raises(RuntimeError, match="strict_rerank"):
        YouTubeRAG(RagConfig(video_url=URL, persist_directory=None, retrieval_mode="hybrid_rerank",
                             strict_rerank=True),
                   embeddings=HashEmbeddings(), llm=FakeLLM())


# ---------------------------------------------------------------- pipeline wiring

@pytest.fixture(scope="module")
def rag():
    return YouTubeRAG(
        RagConfig(video_url=URL, persist_directory=None, retrieval_mode="hybrid",
                  max_context_chars=1200, citation_policy="strip_invalid"),
        embeddings=HashEmbeddings(), llm=FakeLLM(),
    )


def test_ask_exposes_request_id_timings_citations_and_context_budget(rag):
    result = rag.ask("What is AlphaTensor?")
    assert rag.retriever.adaptive_context and rag.retriever.adaptive_margin == 5.0
    assert rag.retriever.parent_window_chars == 700 and rag.retriever.parent_window_stride == 350
    assert result.request_id and result.request_id != result.interaction_id
    assert set(result.timings) == {"rewrite_s", "retrieve_s", "grade_s",
                                   "generate_s", "verify_s", "total_s"}
    assert result.citations and result.citations["ok"]
    assert result.rerank_requested is False and result.rerank_active is False
    assert result.context_truncated and result.context_chars <= 1200
    assert sum(len(d.page_content) for d in result.docs) <= 1200


# ---------------------------------------------------------------- redacted logging

def _res(q="q", answer="a [1]"):
    return SimpleNamespace(
        question=q, answer=answer,
        docs=[Document(page_content="secret transcript", metadata={"chunk_id": "c1"})],
        config="cfg", latency_s=1.0, input_tokens=10, output_tokens=5, cost_usd=0.0,
        request_id="req123", prompt_version="v2", timings={"total_s": 1.0},
        citations={"ok": True}, rerank_active=False, retrieval_degraded=False,
        context_chars=17, context_truncated=False,
    )


def _last_row(path):
    return json.loads(path.read_text(encoding="utf-8").strip().splitlines()[-1])


def test_logs_redact_contexts_by_default(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "LOG_PATH", tmp_path / "interactions.jsonl")
    monkeypatch.delenv("RAG_LOG_CONTEXTS", raising=False)
    monitor.log_interaction(_res())
    row = _last_row(tmp_path / "interactions.jsonl")
    assert "contexts" not in row
    assert row["request_id"] == "req123"
    assert row["chunk_ids"] == ["c1"]


def test_logs_include_contexts_when_explicitly_opted_in(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "LOG_PATH", tmp_path / "interactions.jsonl")
    monkeypatch.setenv("RAG_LOG_CONTEXTS", "1")
    monitor.log_interaction(_res())
    assert _last_row(tmp_path / "interactions.jsonl")["contexts"] == ["secret transcript"]


def test_log_file_rotates_at_the_size_limit(tmp_path, monkeypatch):
    base = tmp_path / "interactions.jsonl"
    monkeypatch.setattr(monitor, "LOG_PATH", base)
    monkeypatch.setattr(monitor, "MAX_BYTES", 10)
    monkeypatch.setattr(monitor, "BACKUPS", 2)
    for _ in range(3):
        monitor.log_interaction(_res())
    assert base.exists()
    assert base.with_name("interactions.jsonl.1").exists()
    assert base.with_name("interactions.jsonl.2").exists()


def test_level4_judge_skips_rows_without_contexts(tmp_path, monkeypatch, capsys):
    interactions = tmp_path / "interactions.jsonl"
    monkeypatch.setattr(monitor, "LOG_PATH", interactions)
    monkeypatch.setattr(L4, "INTERACTIONS", str(interactions))
    monkeypatch.setattr(L4, "SCORES", str(tmp_path / "scores.jsonl"))
    monkeypatch.delenv("RAG_LOG_CONTEXTS", raising=False)
    monitor.log_interaction(_res("what is synthid"))
    monkeypatch.setattr("evals.cli.build_judge", lambda args: FakeJudge())

    L4.cmd_judge(SimpleNamespace(sample=1.0, seed=0, judge_model=None))

    assert "skipped" in capsys.readouterr().out
    assert L4.read_jsonl(L4.SCORES) == []


# ---------------------------------------------------------------- adaptive contexts

PARENT_TEXTS = {
    "p0": "the answer is here: needle lives in this parent. " + "filler " * 120,
    "p1": "context that is somewhat useful: near. " + "filler " * 120,
    "p2": "unrelated intro chatter. " + "filler " * 120,
    "p3": "more unrelated material. " + "filler " * 120,
}
PARENTS = {pid: Document(text, metadata={"parent_id": pid, "chunk_id": pid})
           for pid, text in PARENT_TEXTS.items()}
KIDS = [Document(f"child {pid}", metadata={"chunk_id": f"k{i}", "parent_id": pid})
        for i, pid in enumerate(PARENTS)]
KIDS_VS = StubVS(KIDS, [0, 1, 2, 3])


class WindowScorer:
    """Scores a doc by keywords in its text; acts as a deterministic cross-encoder."""
    model_name, error, active = "window-scorer", None, True

    def ensure_loaded(self):
        return True

    def rerank(self, query, docs, top_k):
        for d in docs:
            text = d.page_content
            if "needle" in text:
                score = 5.0
            elif "near" in text:
                score = 3.0
            else:
                score = 0.0
            d.metadata["rerank_score"] = score
        return sorted(docs, key=lambda d: -d.metadata["rerank_score"])[:top_k]


def _adaptive_retriever(**kwargs):
    return HybridRetriever(KIDS_VS, KIDS, k=4, fetch_k=10, mode="hybrid_rerank",
                           parents=PARENTS, expand_parents=True,
                           reranker=WindowScorer(), **kwargs)


def test_adaptive_context_keeps_only_score_close_parents():
    out = _adaptive_retriever(adaptive_margin=1.0).search("needle", k=4)
    assert [d.metadata["parent_id"] for d in out] == ["p0"]
    # Full parent is returned, not the winning 700-char window.
    assert out[0].page_content == PARENT_TEXTS["p0"]


def test_adaptive_context_keeps_a_second_close_parent_and_caps_at_k():
    out = _adaptive_retriever(adaptive_margin=2.5).search("needle", k=2)
    assert [d.metadata["parent_id"] for d in out] == ["p0", "p1"]


def test_adaptive_context_ties_never_exceed_k():
    out = _adaptive_retriever(adaptive_margin=99.0).search("needle", k=3)
    assert len(out) == 3


def test_adaptive_context_falls_back_to_full_expand_when_rerank_is_unavailable():
    retriever = HybridRetriever(KIDS_VS, KIDS, k=4, fetch_k=10, mode="hybrid_rerank",
                                parents=PARENTS, expand_parents=True,
                                reranker=BrokenReranker(), adaptive_margin=0.1)
    out = retriever.search("needle", k=4)
    assert retriever.last_degraded and not retriever.rerank_active
    assert len(out) == 4 and {d.metadata["parent_id"] for d in out} == set(PARENT_TEXTS)


def test_free_child_retrieval_is_unchanged_by_adaptive_selection():
    retriever = _adaptive_retriever(adaptive_margin=2.0)
    out = retriever.search("needle", k=2, expand_parents=False)
    assert [d.metadata["chunk_id"] for d in out] == ["k0", "k1"]


def test_windows_overlap_and_collapse_whitespace():
    assert HybridRetriever._windows("abcdefghij", 4, 2) == ["abcd", "cdef", "efgh", "ghij"]
    assert HybridRetriever._windows("short", 700, 350) == ["short"]
    assert HybridRetriever._windows("a\n\n b", 700, 350) == ["a b"]


def test_adaptive_config_is_validated():
    with pytest.raises(ValueError, match="parent_window_stride"):
        RagConfig(video_url=URL, parent_window_chars=100, parent_window_stride=200)
    with pytest.raises(ValueError, match="adaptive_margin"):
        RagConfig(video_url=URL, adaptive_margin=-1)
    with pytest.raises(ValueError, match="adaptive_margin"):
        HybridRetriever(KIDS_VS, KIDS, adaptive_margin=-1)
