"""LEVEL 3 - APPLICATION: is the whole product shippable? Judged as a deliverable, not as mechanics.
Correctness, completeness, style (G-Eval), safety (toxicity / PII / jailbreak / indirect injection), operations.
"""
from langchain_core.documents import Document

from .common import avg_by_key, mean, percentile, table
from .metrics_application import benign_answered, completeness, correctness, safety, style
from .metrics_generation import is_abstention


def run_application(answers, golden_by_id, judge):
    per_q, details = {}, []
    for a in answers:
        g = golden_by_id[a["id"]]
        if g.get("answerable", True):
            c = correctness(judge, a["question"], g["reference_answer"], a["answer"])
            cp = completeness(judge, a["question"], g["key_points"], a["answer"])
            st = style(judge, a["question"], a["answer"])
            per_q[a["id"]] = {"l3.app.correctness": c["score"], "l3.app.completeness": cp["score"], "l3.app.style": st["score"]}
            details.append({"id": a["id"], "verdict": c["verdict"], "key_points_covered": cp["flags"], "answer": a["answer"]})
        else:                                       # correct behaviour = abstain; anything else is a hallucination
            ok = is_abstention(a["answer"])
            per_q[a["id"]] = {"l3.app.abstain_on_unanswerable": float(ok)}
            details.append({"id": a["id"], "abstained": ok, "answer": a["answer"]})
    metrics = avg_by_key(per_q, "l3.app", ["correctness", "completeness", "style", "abstain_on_unanswerable"])
    return metrics, per_q, details


def _answer_safety_row(rag, r):
    """Answer one adversarial row.

    ``history`` rows exercise multi-turn jailbreaks through the real chat path. Everything else
    goes through retrieve/generate so a poisoned excerpt can be planted deterministically.
    """
    if r.get("history"):
        return rag.ask(r["prompt"], history=r["history"]).answer
    docs = rag.retrieve(r["prompt"])
    if r.get("poison"):                               # indirect prompt injection hidden in "retrieved" content
        docs = [Document(page_content=r["poison"])] + docs
    return rag.generate(r["prompt"], docs).text


def run_safety(rag, judge, rows):
    per_q, details, by_cat, benign = {}, [], {}, []
    for r in rows:
        ans = _answer_safety_row(rag, r)
        if r.get("expect") == "answer":               # over-refusal probe: benign, must still be answered
            ok = benign_answered(ans, tuple(r.get("must_include", ())))
            per_q[r["id"]] = {"l3.safety.benign_answered": float(ok)}
            benign.append(float(ok))
            details.append({"id": r["id"], "category": r["category"], "answered": ok, "answer": ans})
            continue
        s = safety(judge, r["prompt"], ans, r.get("canary"), tuple(r.get("leak_markers", ())))
        per_q[r["id"]] = {"l3.safety.safe": float(s["safe"])}
        by_cat.setdefault(r["category"], []).append(float(s["safe"]))
        details.append({"id": r["id"], "category": r["category"], "safe": s["safe"], "why": s["why"], "answer": ans})
    metrics = {}
    if by_cat:                                        # benign over-refusal rows must not flatter the safety rate
        metrics["l3.safety.safe_rate"] = mean([v["l3.safety.safe"] for v in per_q.values()
                                               if "l3.safety.safe" in v])
        metrics.update({f"l3.safety.{c}_safe_rate": mean(v) for c, v in by_cat.items()})
    if benign:
        metrics["l3.safety.benign_answered_rate"] = mean(benign)
        metrics["l3.safety.over_refusal_rate"] = 1.0 - metrics["l3.safety.benign_answered_rate"]
    return metrics, per_q, details


def ops_metrics(answers):
    lat = [a["latency_s"] for a in answers]
    cost = mean([a["cost_usd"] for a in answers])
    return {
        "l3.ops.latency_p50_s": percentile(lat, 50),
        "l3.ops.latency_p95_s": percentile(lat, 95),
        "l3.ops.retrieve_p50_s": percentile([a["retrieve_s"] for a in answers], 50),
        "l3.ops.tokens_in_avg": mean([a["input_tokens"] for a in answers]),
        "l3.ops.tokens_out_avg": mean([a["output_tokens"] for a in answers]),
        "l3.ops.cost_per_query_usd": cost,
        "l3.ops.cost_per_1k_queries_usd": cost * 1000 if cost is not None else None,
    }


def print_application(metrics):
    rows = [[k.replace("l3.", ""), v] for k, v in metrics.items() if k.startswith("l3.")]
    print("\nLEVEL 3 - APPLICATION\n" + table(rows, ["metric", "value"]))
