import json
import time
from types import SimpleNamespace

import pytest
from langchain_core.documents import Document

import monitor
from evals import level4_online as L4
from tests.fakes import FakeJudge


@pytest.fixture
def logs(tmp_path, monkeypatch):
    monkeypatch.setattr(monitor, "LOG_PATH", tmp_path / "interactions.jsonl")
    monkeypatch.setattr(L4, "INTERACTIONS", str(tmp_path / "interactions.jsonl"))
    monkeypatch.setattr(L4, "SCORES", str(tmp_path / "scores.jsonl"))
    monkeypatch.setattr(L4, "CANDIDATES", tmp_path / "candidates.jsonl")
    return tmp_path


def _res(q, a="Answer [1]"):
    return SimpleNamespace(question=q, answer=a, docs=[Document(page_content="ctx", metadata={"chunk_id": "x-0001"})],
                           latency_s=1.2, input_tokens=100, output_tokens=20, cost_usd=0.0001, config="cs800_ov150_k4_v1")


def test_capture_feedback_reask_and_harvest(logs, monkeypatch, capsys):
    monkeypatch.setenv("RAG_LOG_CONTEXTS", "1")     # judging needs contexts; default is redacted
    a = monitor.log_interaction(_res("how many scientists use alphafold"), session_id="s1")
    monitor.log_feedback(a, -1)
    monitor.log_interaction(_res("how many scientists use alphafold today"), session_id="s1")   # re-ask
    monitor.log_interaction(_res("what is synthid", "I don't know based on the video."), session_id="s2")

    inter = L4.load_interactions()
    assert len(inter) == 3 and inter[a]["thumbs"] == -1 and inter[a]["reasked"]

    monkeypatch.setattr("evals.cli.build_judge", lambda args: FakeJudge())
    L4.cmd_judge(SimpleNamespace(sample=1.0, seed=0, judge_model=None))
    assert len(L4.read_jsonl(L4.SCORES)) == 3

    L4.cmd_report(SimpleNamespace(baseline=None))
    assert "thumbs_down_rate" in capsys.readouterr().out

    L4.cmd_harvest(None)
    cands = L4.read_jsonl(L4.CANDIDATES)
    assert len(cands) >= 2 and all(c["status"] == "needs_review" for c in cands)
    L4.cmd_harvest(None)                                           # idempotent
    assert len(L4.read_jsonl(L4.CANDIDATES)) == len(cands)


def test_psi_detects_shift():
    same = L4.psi([1, 1, 0.9, 0.85, 1] * 6, [1, 1, 0.9, 0.85, 1] * 6)
    shifted = L4.psi([1, 1, 0.9, 0.85, 1] * 6, [0.3, 0.4, 0.6, 0.7, 0.2] * 6)
    assert same < 0.01 and shifted > 0.25
