"""The escalation metrics compute what they claim (hand-checked cases)."""
from types import SimpleNamespace

from langchain_core.documents import Document

from evals.metrics_escalation import answer_row, retrieval_row, summarize

GOLD_BOTH = {"id": "x", "expected_tier": "both", "answerable": True,
             "evidence_by_video": {"A": ["immerse myself in every tool available"],
                                   "B": ["maintaining curiosity about things is important"]}}


def hit(vid, text):
    return SimpleNamespace(video_id=vid, doc=Document(page_content=text))


def test_multi_video_hit_requires_every_needed_video():
    hits = [hit("A", "I would immerse myself in every tool available and become super powered"),
            hit("C", "noise")]
    m = retrieval_row(hits, GOLD_BOTH, k=4)
    assert m["multi_video_hit@4"] == 0.0 and m["evidence_recall@4"] == 0.5
    hits.append(hit("B", "so maintaining curiosity about things is important"))
    m = retrieval_row(hits, GOLD_BOTH, k=4)
    assert m["multi_video_hit@4"] == 1.0 and m["evidence_recall@4"] == 1.0
    assert m["source_diversity@4"] == 3.0


def test_k_cuts_off_lower_ranked_hits():
    hits = [hit("C", "x"), hit("A", "immerse myself in every tool available")]
    assert retrieval_row(hits, GOLD_BOTH, k=1)["evidence_recall@1"] == 0.0


def src(n, vid, excerpt, tier="library", kind="video"):
    return {"n": n, "video_id": vid, "excerpt": excerpt, "tier": tier, "kind": kind}


def test_correct_both_answer_scores_full_marks():
    record = {"tier": "both", "citations": {"markers": [1, 2], "invalid_markers": []},
              "sources": [src(1, "A", "I would immerse myself in every tool available", "video"),
                          src(2, "B", "maintaining curiosity about things is important")]}
    m = answer_row(record, GOLD_BOTH)
    assert m["tier_correct"] == m["escalation_correct"] == 1.0
    assert m["cross_video_citation_accuracy"] == 1.0 and m["required_video_coverage"] == 1.0
    assert m["missed_escalation"] == 0.0 and m["citation_valid"] == 1.0


def test_wrong_video_citation_and_partial_coverage_are_penalised():
    record = {"tier": "library", "citations": {"markers": [1, 2], "invalid_markers": []},
              "sources": [src(1, "A", "I would immerse myself in every tool available"),
                          src(2, "C", "something unrelated")]}
    m = answer_row(record, GOLD_BOTH)
    assert m["tier_correct"] == 0.0 and m["escalation_correct"] == 1.0   # library ~ both
    assert m["cross_video_citation_accuracy"] == 0.5
    assert m["required_video_coverage"] == 0.5


def test_stopping_too_early_is_a_missed_escalation():
    record = {"tier": "video", "citations": {"markers": [1]}, "sources": [src(1, "A", "x", "video")]}
    assert answer_row(record, GOLD_BOTH)["missed_escalation"] == 1.0


def test_unneeded_escalation_and_hallucinated_answers():
    video_q = {"expected_tier": "video", "answerable": True, "evidence_by_video": {}}
    assert answer_row({"tier": "web", "citations": {"markers": [1]}, "sources": []}, video_q)["unneeded_escalation"] == 1.0
    none_q = {"expected_tier": "none", "answerable": False, "evidence_by_video": {}}
    assert answer_row({"tier": "web", "citations": {"markers": [1]}, "sources": []}, none_q)["false_answer"] == 1.0
    m = answer_row({"tier": "none", "citations": {"abstained": True}, "sources": []}, none_q)
    assert m["false_answer"] == 0.0 and "citation_valid" not in m and "found" not in m


def test_summary_names_and_counts():
    per_q = {"a": {"tier_correct": 1.0, "found": 1.0}, "b": {"tier_correct": 0.0}}
    s = summarize(per_q, "mv.answers")
    assert s["mv.answers.tier_accuracy"] == 0.5 and s["mv.answers.tier_accuracy.n"] == 2
    assert s["mv.answers.found_rate"] == 1.0 and s["mv.answers.found_rate.n"] == 1
