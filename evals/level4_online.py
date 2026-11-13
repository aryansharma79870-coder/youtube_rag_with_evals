"""LEVEL 4 - ONLINE. Reference-free, sampled traffic.  Computed (LLM-judge on a sample) | Captured (just logged)
| Correctness by proxy (thumbs-down, re-asks) | Drift (score distribution vs the offline baseline) | Self-improving loop.

  python -m evals.level4_online judge   --sample 0.2
  python -m evals.level4_online report  --baseline baseline_v0
  python -m evals.level4_online harvest
"""
import argparse
import json
import math
import random

from .common import append_jsonl, mean, percentile, read_jsonl, table, write_jsonl
from .config import CANDIDATES, RUNS
from .metrics_generation import answer_relevance, context_relevance, faithfulness, is_abstention

LOG_DIR = "logs"
INTERACTIONS = f"{LOG_DIR}/interactions.jsonl"
SCORES = f"{LOG_DIR}/scores.jsonl"


def load_interactions():
    inter, order = {}, []
    for e in read_jsonl(INTERACTIONS):
        if e["type"] == "interaction":
            inter[e["id"]] = {**e, "thumbs": 0, "reasked": False}
            order.append(e["id"])
        elif e["type"] == "feedback" and e["id"] in inter:
            inter[e["id"]]["thumbs"] = e["thumbs"]
    mark_reasks(inter)
    return inter


def _tok(s):
    return set(s.lower().split())


def mark_reasks(inter, window_s=180, sim=0.6):
    """Proxy: same session asks a near-identical question again within a few minutes => the first answer failed."""
    by_session = {}
    for i in sorted(inter.values(), key=lambda x: x["ts"]):
        by_session.setdefault(i["session_id"], []).append(i)
    for items in by_session.values():
        for a, b in zip(items, items[1:]):
            ta, tb = _tok(a["question"]), _tok(b["question"])
            if b["ts"] - a["ts"] <= window_s and ta and tb and len(ta & tb) / len(ta | tb) >= sim:
                a["reasked"] = True


def cmd_judge(args):
    from .cli import build_judge
    judge = build_judge(args)
    scored = {s["id"] for s in read_jsonl(SCORES)}
    pool = [i for i in load_interactions().values() if i["id"] not in scored]
    # Faithfulness/context-relevance need the retrieved contexts. They are redacted by default,
    # so skip those rows instead of crashing the whole judging command.
    judgeable = [i for i in pool if i.get("contexts")]
    skipped = len(pool) - len(judgeable)
    random.Random(args.seed).shuffle(judgeable)
    picked = judgeable[: max(1, int(len(judgeable) * args.sample))] if judgeable else []
    for i in picked:
        fa = faithfulness(judge, i["answer"], i["contexts"])
        cr = context_relevance(judge, i["question"], i["contexts"])
        ar = answer_relevance(judge, i["question"], i["answer"])
        append_jsonl(SCORES, {"id": i["id"], "faithfulness": fa["score"],
                              "context_relevance": cr["score"], "answer_relevance": ar["score"]})
    note = ""
    if skipped:
        note = (f" ({skipped} skipped: no contexts; run serving with RAG_LOG_CONTEXTS=1 "
                "if you want them judged)")
    print(f"judged {len(picked)} interactions -> {SCORES}{note}")


def psi(expected, actual, edges=(0, 0.5, 0.8, 0.95, 1.0001)):
    def dist(xs):
        c = [sum(edges[i] <= x < edges[i + 1] for x in xs) for i in range(len(edges) - 1)]
        return [max(v / len(xs), 1e-4) for v in c]
    e, a = dist(expected), dist(actual)
    return sum((ai - ei) * math.log(ai / ei) for ei, ai in zip(e, a))


def cmd_report(args):
    inter = list(load_interactions().values())
    if not inter:
        print("No interactions logged yet. Run the app with RAG_LOG=1."); return
    rated = [i for i in inter if i["thumbs"] != 0]
    rows = [
        ["interactions", len(inter)],
        ["latency_p50_s", percentile([i["latency_s"] for i in inter], 50)],
        ["latency_p95_s", percentile([i["latency_s"] for i in inter], 95)],
        ["cost_per_query_usd", mean([i["cost_usd"] for i in inter])],
        ["tokens_in_avg", mean([i["input_tokens"] for i in inter])],
        ["tokens_out_avg", mean([i["output_tokens"] for i in inter])],
        ["abstain_rate (escalation)", mean([float(is_abstention(i["answer"])) for i in inter])],
        ["thumbs_down_rate", mean([float(i["thumbs"] < 0) for i in rated]) if rated else None],
        ["re_ask_rate (proxy)", mean([float(i["reasked"]) for i in inter])],
    ]
    scores = read_jsonl(SCORES)
    for m in ("faithfulness", "context_relevance", "answer_relevance"):
        rows.append([f"{m} (sampled n={len(scores)})", mean([s[m] for s in scores])])
    print("LEVEL 4 - ONLINE REPORT\n" + table(rows, ["metric", "value"]))

    if args.baseline and scores:
        from .regression import load, resolve
        _, pq = load(resolve(args.baseline))
        base = [v["l2.triad.faithfulness"] for v in pq.values() if "l2.triad.faithfulness" in v]
        live = [s["faithfulness"] for s in scores]
        if base and live:
            p, dm = psi(base, live), mean(live) - mean(base)
            flag = "  <-- DRIFT ALERT" if (p > 0.25 or dm < -0.10) else ""
            print(f"\nDrift on faithfulness vs baseline: PSI={p:.3f}  mean delta={dm:+.3f}{flag}")
            if len(live) < 30:
                print("  (fewer than 30 sampled interactions - treat as a signal, not proof)")


def cmd_harvest(args):
    inter = load_interactions()
    scores = {s["id"]: s for s in read_jsonl(SCORES)}
    have = {c.get("source_interaction") for c in read_jsonl(CANDIDATES)}
    out = []
    for i in inter.values():
        s = scores.get(i["id"], {})
        reasons = [r for r, bad in [("thumbs_down", i["thumbs"] < 0), ("re_asked", i["reasked"]),
                                    ("low_faithfulness", s.get("faithfulness", 1) < 0.7),
                                    ("low_context_relevance", s.get("context_relevance", 1) < 0.3),
                                    ("abstained", is_abstention(i["answer"]))] if bad]
        if reasons and i["id"] not in have:
            out.append({"id": f"prod_{i['id']}", "source_interaction": i["id"], "status": "needs_review",
                        "reasons": reasons, "question": i["question"], "bad_answer": i["answer"],
                        "retrieved_chunk_ids": i["chunk_ids"], "type": "production_failure", "answerable": True,
                        "reference_answer": "", "key_points": [], "evidence": []})
    for o in out:
        append_jsonl(CANDIDATES, o)
    print(f"{len(out)} new candidates -> {CANDIDATES}\n"
          "Next: open the file, fill reference_answer / key_points / evidence (verbatim quotes), move the row into "
          "golden_set.jsonl, then re-run the offline suite. That is the self-improving loop.")


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    j = sub.add_parser("judge"); j.add_argument("--sample", type=float, default=0.2)
    j.add_argument("--seed", type=int, default=0); j.add_argument("--judge-model", default=None)
    r = sub.add_parser("report"); r.add_argument("--baseline")
    sub.add_parser("harvest")
    a = ap.parse_args()
    {"judge": cmd_judge, "report": cmd_report, "harvest": cmd_harvest}[a.cmd](a)


if __name__ == "__main__":
    main()
