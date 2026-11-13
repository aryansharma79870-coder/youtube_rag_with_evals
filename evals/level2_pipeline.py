"""LEVEL 2 - PIPELINE: same metrics, now on the REAL retrieved context, end to end. The RAG triad:
   context relevance -> faithfulness (groundedness) -> answer relevance
"""
from .common import avg_by_key, table
from .dataset import answerable
from .metrics_generation import answer_relevance, context_relevance, faithfulness


def run_pipeline(answers, golden_by_id, judge):
    per_q, details = {}, []
    for a in answers:
        g = golden_by_id[a["id"]]
        if not g.get("answerable", True):
            continue
        cr = context_relevance(judge, a["question"], a["contexts"])
        fa = faithfulness(judge, a["answer"], a["contexts"])
        ar = answer_relevance(judge, a["question"], a["answer"])
        per_q[a["id"]] = {"l2.triad.context_relevance": cr["score"],
                          "l2.triad.faithfulness": fa["score"],
                          "l2.triad.answer_relevance": ar["score"]}
        details.append({"id": a["id"], "question": a["question"], "answer": a["answer"],
                        "relevant_chunks": cr["per_chunk"], "unsupported_claims": fa["unsupported"]})
    metrics = avg_by_key(per_q, "l2.triad", ["context_relevance", "faithfulness", "answer_relevance"])
    return metrics, per_q, details


def diagnose(metrics):
    """Turn the triad into 'which component do I fix?' - the whole point of the triad."""
    cr, fa, ar = (metrics.get(f"l2.triad.{n}") for n in ("context_relevance", "faithfulness", "answer_relevance"))
    tips = []
    if cr is not None and cr < 0.6:
        tips.append("LOW context_relevance -> retriever is feeding noise: tune chunk size/overlap, k, add reranker / hybrid search.")
    if fa is not None and fa < 0.85:
        tips.append("LOW faithfulness -> generator adds unsupported claims: tighten prompt, temperature 0, add a groundedness-check step.")
    if ar is not None and ar < 0.8:
        tips.append("LOW answer_relevance -> answers drift from the question: query rewriting, prompt, check retrieval misses.")
    if not tips:
        tips.append("Triad looks healthy. Look at Level 3 (correctness/completeness) for what the triad cannot see.")
    return tips


def print_pipeline(metrics):
    rows = [[k.replace("l2.triad.", ""), v] for k, v in metrics.items() if k.startswith("l2.triad.")]
    print("\nLEVEL 2 - RAG TRIAD (real retrieval, end to end)\n" + table(rows, ["metric", "score"]))
    for t in diagnose(metrics):
        print("  >", t)
