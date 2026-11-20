"""Evaluate multi-video retrieval and escalating answers on evals/datasets/multivideo_candidates.jsonl.

    # free: retrieval only (local embeddings + reranker, no API calls)
    python -m evals.run_escalation --label mv_retrieval --mode retrieval

    # answers: generates with Gemini (+ live web search for web-tier questions); scoring is free
    python -m evals.run_escalation --label mv_answers --mode answers

    # + judged correctness (more Gemini calls)
    python -m evals.run_escalation --label mv_answers_judged --mode answers --judge

Results are saved under evals/runs/<timestamp>_<label>/ like every other run. The dataset rows are
drafts ("reviewed": false) until a human has checked the reference answers; the summary records
how many reviewed rows were used so nobody quotes unreviewed numbers as final.
"""
from __future__ import annotations

import argparse
import json
import os
import time
from datetime import datetime
from pathlib import Path

from dotenv import load_dotenv

load_dotenv()

from .common import read_jsonl, table, write_jsonl
from .config import DATASETS, RUNS
from .metrics_escalation import answer_row, retrieval_row, summarize
from escalation import is_multi_video_question

DATASET = DATASETS / "multivideo_candidates.jsonl"


def build_corpus(chroma_dir: str):
    from corpus import VideoCorpus
    corpus = VideoCorpus(persist_directory=chroma_dir)
    return corpus


def load_rows(path: Path, max_questions: int | None, reviewed_only: bool):
    rows = read_jsonl(path)
    if reviewed_only:
        rows = [r for r in rows if r.get("reviewed")]
    return rows[:max_questions] if max_questions else rows


def run(args):
    os.environ["RAG_LOG"] = "0"
    rows = load_rows(Path(args.dataset), args.max_questions, args.reviewed_only)
    if args.ids:
        wanted = {i.strip() for i in args.ids.split(",")}
        rows = [r for r in rows if r["id"] in wanted]
    videos = sorted({v for r in rows for v in r["library"]})
    corpus = build_corpus(args.chroma_dir)
    for vid in videos:
        corpus.ensure_loaded(vid)

    per_q, details, metrics = {}, [], {}
    if args.mode == "retrieval":
        for r in rows:
            if not r.get("evidence_by_video"):
                continue
            balanced = args.balanced and is_multi_video_question(r["question"])
            hits = corpus.search(r["question"], k=args.k, video_ids=r["library"], balanced=balanced)
            m = retrieval_row(hits, r, args.k)
            per_q[r["id"]] = m
            details.append({"id": r["id"], "question": r["question"], **m,
                            "retrieved": [{"video_id": h.video_id, "start_s": h.doc.metadata.get("start_s")}
                                          for h in hits]})
        metrics = summarize(per_q, "mv.retrieval")
    else:
        from agent_tools import web_search_results
        from escalation import EscalatingAnswerer
        import youtube_search
        answerer = EscalatingAnswerer(
            corpus, web_search=None if args.no_web else web_search_results,
            related_search=youtube_search.search_videos if youtube_search.available() else None)
        judge = None
        if args.judge:
            from .judge import Judge
            from .metrics_application import correctness
            judge = Judge()
        for r in rows:
            started = time.perf_counter()
            ans = answerer.answer(r["question"], [r["home_video"]], r["library"],
                                  request_timeout_s=args.request_timeout)
            record = {"id": r["id"], "tier": ans.tier, "answer": ans.answer, "sources": ans.sources,
                      "citations": ans.citations, "attempts": [a.__dict__ for a in ans.attempts],
                      "latency_s": time.perf_counter() - started, "cost_usd": ans.cost_usd}
            m = answer_row(record, r)
            if judge and r.get("answerable", True) and r["expected_tier"] != "none" and ans.found:
                verdict = correctness(judge, r["question"], r["reference_answer"], ans.answer)
                m["answer_correctness"] = verdict["score"]
            per_q[r["id"]] = m
            details.append({**record, "expected_tier": r["expected_tier"], **m})
            if args.sleep:
                time.sleep(args.sleep)
        metrics = summarize(per_q, "mv.answers")
        metrics["mv.answers.latency_p50_s"] = sorted(d["latency_s"] for d in details)[len(details) // 2] if details else None
        metrics["mv.answers.cost_total_usd"] = sum(d["cost_usd"] for d in details)

    run_dir = RUNS / f"{datetime.now():%Y%m%d_%H%M%S}_{args.label}"
    run_dir.mkdir(parents=True, exist_ok=True)
    summary = {"label": args.label, "timestamp": datetime.now().isoformat(timespec="seconds"),
               "mode": args.mode, "dataset": str(args.dataset), "n_rows": len(rows),
               "n_reviewed_rows": sum(bool(r.get("reviewed")) for r in rows),
               "k": args.k, "balanced": bool(getattr(args, "balanced", False)),
               "ids": args.ids or "all", "metrics": metrics}
    (run_dir / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    (run_dir / "per_question.json").write_text(json.dumps(per_q, indent=2), encoding="utf-8")
    write_jsonl(run_dir / "details.jsonl", details)
    shown = [[k.split(".", 2)[-1], v] for k, v in metrics.items() if not k.endswith(".n") and v is not None]
    print(table(shown, ["metric", "value"]))
    print(f"\nrows: {len(rows)} (reviewed: {summary['n_reviewed_rows']})  saved -> {run_dir}")
    return run_dir, summary


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--label", required=True)
    p.add_argument("--mode", choices=("retrieval", "answers"), default="retrieval")
    p.add_argument("--dataset", default=str(DATASET))
    p.add_argument("--k", type=int, default=6)
    p.add_argument("--max-questions", type=int, default=None)
    p.add_argument("--reviewed-only", action="store_true")
    p.add_argument("--ids", default="", help="comma-separated question ids to run (default: all)")
    p.add_argument("--balanced", action="store_true",
                   help="retrieval mode: per-video balanced search for comparison questions")
    p.add_argument("--judge", action="store_true")
    p.add_argument("--no-web", action="store_true")
    p.add_argument("--request-timeout", type=float, default=90.0)
    p.add_argument("--sleep", type=float, default=0.0, help="seconds between questions (free-tier RPM)")
    p.add_argument("--chroma-dir", default=os.getenv("RAG_EVAL_CHROMA_DIR", "./chroma_eval"))
    run(p.parse_args())


if __name__ == "__main__":
    main()
