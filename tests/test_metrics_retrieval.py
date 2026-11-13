import pytest

from evals.metrics_retrieval import covers, retrieval_metrics

EV = ["the nuclear pore complex it's one of the biggest proteins in the body"]
HIT = "so there is this protein called the nuclear pore complex, it's one of the biggest proteins in the body. [music] huge"
MISS = "alphago played move 37 on the fifth line of the board"


def test_covers_ignores_tags_and_case():
    assert covers(HIT, EV[0])
    assert not covers(MISS, EV[0])


def test_perfect_retrieval():
    m = retrieval_metrics([HIT, MISS, MISS + " x", MISS + " y"], EV, 4)
    assert m["hit@4"] == 1 and m["recall@4"] == 1 and m["mrr@4"] == 1 and m["precision@4"] == 0.25


def test_rank_matters_for_mrr_and_ndcg():
    top = retrieval_metrics([MISS, HIT], EV, 2)
    assert top["mrr@2"] == pytest.approx(0.5)
    assert 0 < top["ndcg@2"] < 1


def test_no_hit():
    m = retrieval_metrics([MISS, MISS + " a"], EV, 2)
    assert m["hit@2"] == 0 and m["recall@2"] == 0 and m["mrr@2"] == 0


def test_duplicates_are_detected():
    assert retrieval_metrics([HIT, HIT, MISS, MISS], EV, 4)["dup_rate@4"] == 0.5


def test_recall_counts_evidence_spans():
    ev2 = EV + ["alphago played move 37 on the fifth line of the board"]
    assert retrieval_metrics([HIT, MISS], ev2, 2)["recall@2"] == 1
    assert retrieval_metrics([HIT], ev2, 1)["recall@1"] == 0.5
