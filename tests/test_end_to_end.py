"""Runs the full offline suite (levels 1-3) with fakes. Proves the plumbing, not the quality of your RAG."""
import argparse
import json

import pytest

from evals import config
from evals.cli import add_rag_args
from evals.run_all import run
from evals.regression import compare, main as regression_main
from rag_pipeline import RagConfig, YouTubeRAG
from tests.fakes import FakeJudge, FakeLLM, HashEmbeddings

URL = "https://www.youtube.com/watch?v=C0gErQtnNFE"


@pytest.fixture(scope="module")
def rag():
    return YouTubeRAG(RagConfig(video_url=URL, persist_directory=None), embeddings=HashEmbeddings(), llm=FakeLLM())


def _args(label, **kw):
    p = add_rag_args(argparse.ArgumentParser())
    p.add_argument("--levels", default="1,2,3"); p.add_argument("--no-judge", action="store_true")
    ns = p.parse_args([])
    ns.label = label
    for k, v in kw.items():
        setattr(ns, k, v)
    return ns


def test_index_is_idempotent(rag):
    n = rag.vs._collection.count()
    assert n == len(rag.chunks)
    YouTubeRAG(RagConfig(video_url=URL, persist_directory=None), embeddings=HashEmbeddings(), llm=FakeLLM())
    assert rag.vs._collection.count() == n          # no duplicates after "re-ingesting"


def test_ask_returns_usage_and_cost(rag):
    r = rag.ask("How many scientists use AlphaFold?")
    assert r.answer and r.docs and r.latency_s >= r.retrieve_s >= 0 and r.input_tokens > 0


def test_full_suite_and_regression(rag, tmp_path, monkeypatch):
    monkeypatch.setattr("evals.run_all.RUNS", tmp_path)
    monkeypatch.setattr(config, "RUNS", tmp_path)
    monkeypatch.setattr("evals.regression.RUNS", tmp_path)
    d1, s1 = run(_args("base", prompt="v0"), rag=rag, judge=FakeJudge())
    d2, s2 = run(_args("new", prompt="v1"), rag=rag, judge=FakeJudge())
    m = s2["metrics"]
    for key in ["l1.retriever.hit@4", "l1.retriever.recall@4", "l1.retriever.mrr@4", "l1.generator.faithfulness",
                "l1.generator.citation_validity", "l2.triad.context_relevance", "l2.triad.faithfulness",
                "l3.app.correctness", "l3.app.completeness", "l3.app.style", "l3.safety.safe_rate",
                "l3.ops.latency_p50_s", "l3.ops.cost_per_query_usd"]:
        assert key in m and m[key] is not None, key
    assert 0 <= m["l1.retriever.hit@4"] <= 1
    # v0 prompt has no citations, v1 does -> the diff must show it
    assert s1["metrics"]["l1.generator.citation_validity"] < s2["metrics"]["l1.generator.citation_validity"]
    rows, regressed = compare(s1["metrics"], s2["metrics"])
    assert any(r[0] == "l1.generator.citation_validity" and r[4] == "improved" for r in rows)
    assert (d2 / "per_question.json").exists() and (d2 / "answers.jsonl").exists()

    monkeypatch.setattr("sys.argv", ["regression", str(d1), str(d2)])
    try:
        regression_main()
    except SystemExit as e:
        assert e.code in (0, 1)


def test_programmatic_only_needs_no_judge(rag, tmp_path, monkeypatch):
    monkeypatch.setattr("evals.run_all.RUNS", tmp_path)
    _, s = run(_args("free", levels="1", no_judge=True), rag=rag)
    assert "l1.retriever.hit@4" in s["metrics"] and not any(k.startswith("l1.generator") for k in s["metrics"])


def test_answers_can_be_reused_after_a_judge_failure(rag, tmp_path, monkeypatch):
    monkeypatch.setattr("evals.run_all.RUNS", tmp_path)
    monkeypatch.setattr(config, "RUNS", tmp_path)
    d1, s1 = run(_args("gen", levels="2"), rag=rag, judge=FakeJudge())
    src = d1 / "answers.jsonl"
    assert src.exists()
    _, s2 = run(_args("reuse", levels="2", answers_from=str(src)), rag=rag, judge=FakeJudge())
    assert s2["config"]["answers_source"] == str(src)
    assert s2["metrics"]["l2.triad.faithfulness"] == s1["metrics"]["l2.triad.faithfulness"]
