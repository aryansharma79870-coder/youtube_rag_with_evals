"""How trustworthy is the claim-verification badge? Evaluate the verifier on hand-labelled claims.

    python -m evals.run_verifier --label verifier_v1            # model verifier (Gemini)
    python -m evals.run_verifier --label verifier_lexical --lexical   # free fallback only

Each row is a real transcript excerpt plus a claim written to be supported, partly supported, or
unsupported (a changed number, an invented fact, a contradiction). Metrics:

  accuracy                exact label agreement (supported / partial / unsupported)
  unsupported_recall      share of unsupported claims the verifier flags as unsupported
                          (the badge's main job: catching fabrications)
  false_alarm_rate        share of supported claims it wrongly calls unsupported
  lenient_accuracy        partial counted as correct when the verifier says partial OR unsupported
"""
from __future__ import annotations

import argparse
import json
import time
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

from .common import mean, read_jsonl, table, write_jsonl
from .config import DATASETS, RUNS

DATASET = DATASETS / "claim_verification_set.jsonl"


def score(rows: list[dict], predicted: dict[str, str]) -> dict:
    sup = [r for r in rows if r["label"] == "supported"]
    uns = [r for r in rows if r["label"] == "unsupported"]
    par = [r for r in rows if r["label"] == "partial"]
    out = {
        "accuracy": mean([predicted[r["id"]] == r["label"] for r in rows]),
        "unsupported_recall": mean([predicted[r["id"]] == "unsupported" for r in uns]) if uns else None,
        "false_alarm_rate": mean([predicted[r["id"]] == "unsupported" for r in sup]) if sup else None,
        "lenient_accuracy": mean([
            predicted[r["id"]] == r["label"] or (r["label"] == "partial" and predicted[r["id"]] in ("partial", "unsupported"))
            for r in rows]),
        "n": len(rows), "n_supported": len(sup), "n_partial": len(par), "n_unsupported": len(uns),
    }
    return out


def run(args):
    from verification import verify_answer
    rows = read_jsonl(args.dataset)
    llm = None
    if not args.lexical:
        from llm import get_llm
        llm = get_llm(max_output_tokens=300, timeout=60)
    predicted, details = {}, []
    for r in rows:
        v = verify_answer(f"{r['claim'].rstrip('.')} [1].", [{"excerpt": r["excerpt"]}], llm=llm,
                          deadline=time.monotonic() + 90)
        status = v.claims[0].status if v.claims else "uncited"
        predicted[r["id"]] = status
        details.append({"id": r["id"], "label": r["label"], "predicted": status, "method": v.method,
                        "reason": v.claims[0].reason if v.claims else "", "claim": r["claim"]})
        if args.sleep:
            time.sleep(args.sleep)
    metrics = score(rows, predicted)
    methods = {d["method"] for d in details}
    run_dir = RUNS / f"{datetime.now():%Y%m%d_%H%M%S}_{args.label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {"label": args.label, "timestamp": datetime.now().isoformat(timespec="seconds"),
               "verifier": "lexical" if args.lexical else "llm", "methods_used": sorted(methods),
               "metrics": metrics}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    write_jsonl(run_dir / "details.jsonl", details)
    print(table([[k, v] for k, v in metrics.items()], ["metric", "value"]))
    wrong = [d for d in details if d["predicted"] != d["label"]]
    for d in wrong:
        print(f"  {d['id']}: label={d['label']} predicted={d['predicted']} ({d['method']}) - {d['claim'][:70]}")
    print(f"\nmethods used: {sorted(methods)}  saved -> {run_dir}")
    return run_dir, summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True)
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--lexical", action="store_true", help="free word-overlap fallback only (no model)")
    p.add_argument("--sleep", type=float, default=0.0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
