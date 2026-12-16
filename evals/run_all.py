"""One command to run the offline suite and save a comparable run.

  python -m evals.run_all --label baseline_v0 --prompt v0 --levels 1 --no-judge   # Step 1a: retriever only, FREE
  python -m evals.run_all --label baseline_v0 --prompt v0 --levels 1              # Step 1b: + generator (needs API key)
  python -m evals.run_all --label baseline_v0 --prompt v0 --levels 1,2,3          # the whole offline suite
  python -m evals.run_all --label chunk500 --chunk-size 500 --chunk-overlap 100   # a change -> new run -> diff it
"""
import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv
load_dotenv()

from .cli import add_rag_args, build_judge, build_rag
from .common import read_jsonl, write_jsonl
from .config import GATES, K_VALUES, RUNS
from .dataset import load_golden, load_safety
from .level1_component import print_generator, print_retriever, run_generator, run_retriever
from .level2_pipeline import print_pipeline, run_pipeline
from .level3_application import ops_metrics, print_application, run_application, run_safety

def collect_answers(rag, rows, retries=3):
    answers = []
    for r in rows:
        for attempt in range(retries):
            try:
                res = rag.ask(r["question"])
                break
            except Exception:
                if attempt == retries - 1:
                    raise
                time.sleep(2 ** (attempt + 1) * 2)
        answers.append({
            "id": r["id"], "question": r["question"], "answer": res.answer,
            "contexts": [d.page_content for d in res.docs],
            "chunk_ids": [d.metadata.get("chunk_id") for d in res.docs],
            "timestamps": [d.metadata.get("timestamp") for d in res.docs],
            "latency_s": res.latency_s, "retrieve_s": res.retrieve_s,
            "input_tokens": res.input_tokens, "output_tokens": res.output_tokens, "cost_usd": res.cost_usd,
            "request_id": getattr(res, "request_id", None),
            "prompt_version": getattr(res, "prompt_version", None),
            "timings": getattr(res, "timings", None),
            "citations": getattr(res, "citations", None),
            "rerank_requested": getattr(res, "rerank_requested", None),
            "rerank_active": getattr(res, "rerank_active", None),
            "retrieval_degraded": getattr(res, "retrieval_degraded", None),
            "context_chars": getattr(res, "context_chars", None),
            "context_truncated": getattr(res, "context_truncated", None),
        })
    return answers


def summarize_runtime(answers):
    """Cheap serving-health facts, so a run proves more than quality."""
    answers = answers or []
    cites = [a.get("citations") for a in answers if a.get("citations")]
    return {
        "answers": len(answers),
        "rerank_requested": sum(bool(a.get("rerank_requested")) for a in answers),
        "rerank_active": sum(bool(a.get("rerank_active")) for a in answers),
        "retrieval_degraded": sum(bool(a.get("retrieval_degraded")) for a in answers),
        "context_truncated": sum(bool(a.get("context_truncated")) for a in answers),
        "avg_context_chars": (sum(a.get("context_chars") or 0 for a in answers) / len(answers)) if answers else None,
        "answers_with_invalid_citations": sum(not c.get("ok", True) for c in cites),
        "stripped_markers": sum(c.get("stripped") or 0 for c in cites),
    }


def save_run(run_dir, summary, per_q, details, answers):
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "per_question.json").write_text(json.dumps(per_q, indent=2), encoding="utf-8")
    for name, rows in details.items():
        write_jsonl(run_dir / f"details_{name}.jsonl", rows)
    if answers:
        write_jsonl(run_dir / "answers.jsonl", answers)


def run(args, rag=None, judge=None):
    os.environ["RAG_LOG"] = "0"                      # never pollute production logs with eval traffic
    levels = {int(x) for x in args.levels.split(",")}
    safety_only = getattr(args, "safety_only", False)
    if safety_only:                                  # ~20 generations instead of 26 answers + full L3
        levels = {3}
    rows = load_golden(max_questions=args.max_questions)
    gold = {r["id"]: r for r in rows}
    rag = rag or build_rag(args)
    need_judge = (not args.no_judge) and (levels & {1, 2, 3})
    judge = judge or (build_judge(args) if need_judge else None)

    metrics, per_q, details, answers = {}, {}, {}, None
    errors = []

    def merge(m, p, d, name):
        metrics.update(m)
        for qid, v in p.items():
            per_q.setdefault(qid, {}).update(v)
        details[name] = d

    def stage(name, fn):
        """A failing stage (e.g. a free-tier 429) must not throw away earlier results."""
        try:
            return fn()
        except Exception as exc:  # noqa: BLE001 - record and keep the partial run
            msg = f"{name}: {type(exc).__name__}: {exc}"
            errors.append(msg)
            print(f"\n!! {name} failed; continuing and saving partial results.\n   {msg}", flush=True)
            return None

    if 1 in levels:
        got = stage("l1_retriever", lambda: run_retriever(rag, rows))
        if got:
            m, p, d = got
            merge(m, p, d, "l1_retriever"); print_retriever(metrics)
        if judge:
            got = stage("l1_generator", lambda: run_generator(rag, judge, rows, args.prompt, args.context))
            if got:
                m, p, d = got
                merge(m, p, d, "l1_generator"); print_generator(metrics)

    if levels & {2, 3} and not judge:
        print("Levels 2/3 need an LLM judge - skipped because of --no-judge.")
    if judge and levels & {2, 3}:
        answers_from = getattr(args, "answers_from", None)
        if answers_from:
            # Reuse a previous generation pass (e.g. the judge died on a network blip, but the
            # answers are fine). Saves quota and makes long free-tier runs resumable.
            src = Path(answers_from)
            if src.is_dir():
                src = src / "answers.jsonl"
            answers = [a for a in read_jsonl(src) if a.get("id") in gold]
            if not answers:
                raise SystemExit(f"--answers-from {src} contained no matching question ids")
            print(f"Reusing {len(answers)} answers from {src} (generation skipped).", flush=True)
        else:
            if not safety_only:                      # safety-only must not spend quota on the golden set
                answers = stage("collect_answers", lambda: collect_answers(rag, rows)) or []
        if 2 in levels and answers:
            got = stage("l2_pipeline", lambda: run_pipeline(answers, gold, judge))
            if got:
                m, p, d = got
                merge(m, p, d, "l2_pipeline"); print_pipeline(metrics)
        if 3 in levels:
            if answers:
                got = stage("l3_application", lambda: run_application(answers, gold, judge))
                if got:
                    m, p, d = got
                    merge(m, p, d, "l3_application")
            got = stage("l3_safety", lambda: run_safety(rag, judge, load_safety()))
            if got:
                m, p, d = got
                merge(m, p, d, "l3_safety")
            if answers:
                metrics.update(ops_metrics(answers))
            print_application(metrics)

    run_dir = RUNS / f"{datetime.now():%Y%m%d_%H%M%S}_{args.label}"
    summary = {"label": args.label, "timestamp": datetime.now().isoformat(timespec="seconds"),
               "config": {"chunk_size": args.chunk_size, "chunk_overlap": args.chunk_overlap, "k": args.k,
                          "chunk_strategy": getattr(args, "chunk_strategy", None),
                          "parent_size": getattr(args, "parent_size", None),
                          "parent_child": not getattr(args, "no_parent_child", False),
                          "retrieval": getattr(args, "retrieval", None),
                          "fetch_k": getattr(args, "fetch_k", None),
                          "adaptive_context": not getattr(args, "no_adaptive_context", False),
                          "adaptive_margin": getattr(args, "adaptive_margin", None),
                          "adaptive_parent_pool": getattr(args, "adaptive_parent_pool", None),
                          "adaptive_candidates": getattr(args, "adaptive_candidates", None),
                          "parent_window_chars": getattr(args, "parent_window_chars", None),
                          "parent_window_stride": getattr(args, "parent_window_stride", None),
                          "mmr": bool(getattr(args, "mmr", False)),
                          "agentic": bool(getattr(args, "agentic", False)),
                          "query_rewrite": bool(getattr(args, "query_rewrite", False)),
                          "crag": bool(getattr(args, "crag", False)),
                          "verify": bool(getattr(args, "verify", False)),
                          "prompt": args.prompt, "judge_model": judge.model if judge else None,
                          "n_questions": len(rows),
                          "answers_source": getattr(args, "answers_from", None),
                          "request_timeout_s": getattr(args, "request_timeout", None),
                          "max_context_chars": getattr(args, "max_context_chars", None),
                          "max_output_tokens": getattr(args, "max_output_tokens", None),
                          "strict_rerank": bool(getattr(args, "strict_rerank", False)),
                          "citation_policy": getattr(args, "citation_policy", None),
                          "citation_tolerance_s": getattr(args, "citation_tolerance", None)},
               "runtime": summarize_runtime(answers),
               "errors": errors,
               "metrics": metrics}
    save_run(run_dir, summary, per_q, details, answers)
    print(f"\nSaved -> {run_dir}")
    failing = [f"{k}={metrics[k]:.3f} < {v}" for k, v in GATES.items() if metrics.get(k) is not None and metrics[k] < v]
    if failing:
        print("Below starter gates:", "; ".join(failing))
    return run_dir, summary


def main():
    p = add_rag_args(argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter))
    p.add_argument("--levels", default="1,2,3")
    p.add_argument("--no-judge", action="store_true", help="programmatic metrics only (no LLM calls)")
    p.add_argument("--answers-from", default=None,
                   help="reuse answers.jsonl (or a run directory) from a previous run; skips generation")
    p.add_argument("--safety-only", action="store_true",
                   help="re-judge the safety set only (skips golden answers and L3 app metrics)")
    run(p.parse_args())


if __name__ == "__main__":
    main()
