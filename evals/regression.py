"""REGRESSION - 'an activity, not new metrics'. Changed chunking / model / prompt? Re-run the suite, read the diff.

  python -m evals.regression baseline_v0 chunk500            # run folder names (or full paths)
  python -m evals.regression baseline_v0 chunk500 --max-drop 0.03   # exit code 1 if anything regressed (CI)
"""
import argparse
import json
import re
import sys

from .common import table
from .config import LOWER_IS_BETTER, RUNS


def resolve(name):
    from pathlib import Path
    p = Path(name)
    if p.exists():
        return p
    hits = sorted(RUNS.glob(f"*{name}*"))
    if not hits:
        raise SystemExit(f"No run matching '{name}' in {RUNS}")
    return hits[-1]                                   # newest match


def load(run_dir):
    s = json.loads((run_dir / "summary.json").read_text())
    pq = json.loads((run_dir / "per_question.json").read_text())
    return s, pq


def lower_better(k):
    return any(t in k for t in LOWER_IS_BETTER)


def compare(base, new, max_drop=0.03):
    rows, regressed = [], []
    for k in sorted(set(base) | set(new)):
        b, n = base.get(k), new.get(k)
        if b is None or n is None:
            rows.append([k, b, n, None, "n/a"]); continue
        d = n - b
        if lower_better(k):
            bad = n > b * 1.25 and abs(d) > 1e-9
            good = n < b * 0.9
        else:
            bad, good = d < -max_drop, d > max_drop
        status = "REGRESSED" if bad else ("improved" if good else "same")
        if bad:
            regressed.append(k)
        rows.append([k, b, n, d, status])
    return rows, regressed


def headline(metrics, ks):
    """hide retriever metrics at k values nobody is using (keeps the diff readable)"""
    out = {}
    for key, v in metrics.items():
        m = re.search(r"@(\d+)$", key)
        if not m or int(m.group(1)) in ks:
            out[key] = v
    return out


def flips(pq_base, pq_new, metric, thr=0.5):
    out = []
    for qid in pq_base:
        b, n = pq_base[qid].get(metric), pq_new.get(qid, {}).get(metric)
        if b is not None and n is not None and (b >= thr) != (n >= thr):
            out.append((qid, b, n))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("base"); ap.add_argument("new")
    ap.add_argument("--max-drop", type=float, default=0.03)
    ap.add_argument("--all", action="store_true", help="show retriever metrics for every k")
    a = ap.parse_args()
    (sb, pb), (sn, pn) = load(resolve(a.base)), load(resolve(a.new))
    print(f"BASE: {sb['label']} {sb['config']}\nNEW : {sn['label']} {sn['config']}\n")
    mb, mn = sb["metrics"], sn["metrics"]
    if not a.all:
        ks = {sb["config"]["k"], sn["config"]["k"], 10}
        mb, mn = headline(mb, ks), headline(mn, ks)
    rows, regressed = compare(mb, mn, a.max_drop)
    print(table(rows, ["metric", "base", "new", "delta", "status"]))

    k = sn["config"]["k"]
    for metric in (f"l1.retriever.hit@{k}", "l2.triad.faithfulness", "l3.app.correctness"):
        fl = flips(pb, pn, metric)
        if fl:
            print(f"\nQuestions that flipped on {metric}:")
            for qid, b, n in fl:
                print(f"  {qid}: {b:.2f} -> {n:.2f}  ({'BROKE' if n < b else 'FIXED'})")
    if regressed:
        print("\nREGRESSIONS:", ", ".join(regressed))
        sys.exit(1)
    print("\nNo regressions.")


if __name__ == "__main__":
    main()
