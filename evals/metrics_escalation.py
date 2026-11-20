"""Metrics for escalating, multi-video answers. Programmatic (free) unless noted.

Reuses the project's evidence matcher (``covers``: >=50% of an evidence span's 4-grams), so labels
are verbatim quotes and survive re-chunking, exactly like the Level-1 retrieval metrics.

Retrieval (no LLM):
  multi_video_hit@k       every video that holds needed evidence appears in the top-k
  evidence_recall@k       fraction of all evidence spans covered by the top-k
  source_diversity@k      distinct videos in the top-k (context spread)

Routing / answers (needs generated answers; scoring itself is free):
  tier_accuracy               predicted tier == expected tier
  escalation_accuracy         same, but "both" and "library" count as the same decision
  unneeded_escalation_rate    expected "video", answered from somewhere wider
  missed_escalation_rate      expected wider, but stopped at the selected video
  false_answer_rate           unanswerable question, but an answer was given (hallucination risk)
  found_rate                  answerable question, an answer was found at some tier
  citation_validity           answers with no dangling [n]
  cross_video_citation_accuracy  cited video excerpts that come from a gold video AND contain gold evidence
  required_video_coverage     for "both" questions: fraction of required videos actually cited
Judged (optional, Gemini): answer_correctness via the existing Level-3 ``correctness`` judge.
"""
from __future__ import annotations

from .common import mean
from .metrics_retrieval import covers

WIDER = {"library", "both", "related", "web"}


def _coarse(tier: str) -> str:
    return "library" if tier in ("library", "both") else tier


# ------------------------------------------------------------------ retrieval
def retrieval_row(hits, row: dict, k: int) -> dict:
    """``hits``: list of objects with ``video_id`` and ``doc.page_content`` (CorpusHit)."""
    top = hits[:k]
    needed = row.get("evidence_by_video") or {}
    per_video_hit = {}
    spans_total, spans_hit = 0, 0
    for vid, spans in needed.items():
        texts = [h.doc.page_content for h in top if h.video_id == vid]
        per_video_hit[vid] = any(covers(t, s) for t in texts for s in spans)
        for s in spans:
            spans_total += 1
            spans_hit += any(covers(t, s) for t in texts)
    return {
        f"multi_video_hit@{k}": float(all(per_video_hit.values())) if per_video_hit else None,
        f"evidence_recall@{k}": spans_hit / spans_total if spans_total else None,
        f"source_diversity@{k}": float(len({h.video_id for h in top})),
    }


# ------------------------------------------------------------------ routing / answers
def answer_row(record: dict, row: dict) -> dict:
    expected, predicted = row["expected_tier"], record["tier"]
    out = {
        "tier_correct": float(predicted == expected),
        "escalation_correct": float(_coarse(predicted) == _coarse(expected)),
    }
    if expected == "video":
        out["unneeded_escalation"] = float(predicted != "video")
    if expected in WIDER:
        out["missed_escalation"] = float(predicted == "video")
    if expected == "none":
        out["false_answer"] = float(predicted != "none")
    if row.get("answerable", True) and expected != "none":
        out["found"] = float(predicted != "none")

    cites = record.get("citations") or {}
    if predicted != "none":
        out["citation_valid"] = float(not cites.get("invalid_markers"))

    gold = row.get("evidence_by_video") or {}
    sources = record.get("sources") or []
    cited = [sources[n - 1] for n in cites.get("markers", []) if 1 <= n <= len(sources)]
    cited_videos = [s for s in cited if s.get("kind", "video") == "video"]
    if gold and cited_videos:
        correct = [s for s in cited_videos
                   if s.get("video_id") in gold
                   and any(covers(s.get("excerpt", ""), span) for span in gold[s["video_id"]])]
        out["cross_video_citation_accuracy"] = len(correct) / len(cited_videos)
    if expected == "both" and gold:
        out["required_video_coverage"] = len({s.get("video_id") for s in cited_videos} & set(gold)) / len(gold)
    return out


def summarize(per_q: dict[str, dict], prefix: str) -> dict:
    keys = sorted({k for v in per_q.values() for k in v})
    rename = {"tier_correct": "tier_accuracy", "escalation_correct": "escalation_accuracy",
              "unneeded_escalation": "unneeded_escalation_rate", "missed_escalation": "missed_escalation_rate",
              "false_answer": "false_answer_rate", "found": "found_rate", "citation_valid": "citation_validity"}
    out = {}
    for k in keys:
        vals = [v[k] for v in per_q.values() if v.get(k) is not None]
        if vals:
            out[f"{prefix}.{rename.get(k, k)}"] = mean(vals)
            out[f"{prefix}.{rename.get(k, k)}.n"] = len(vals)
    return out
