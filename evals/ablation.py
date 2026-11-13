"""FREE ablation lab: prove which retrieval/chunking upgrade actually helps.

Examples
--------
  # Compare the four chunking strategies with the same hybrid retriever
  python -m evals.ablation --chunk-strategies recursive,sentence,semantic,time_window --retrieval-modes hybrid

  # Compare dense vs BM25 vs hybrid vs hybrid+rerank on the best chunker
  python -m evals.ablation --chunk-strategies time_window --retrieval-modes dense,bm25,hybrid,hybrid_rerank

No LLM judge is used, so this is free and fast. The output is the table you put in your README:
"baseline vs each upgrade, with the delta".
"""
from __future__ import annotations

import argparse
import copy
import json
import time
from datetime import datetime

from dotenv import load_dotenv

load_dotenv()

from .cli import add_rag_args, build_rag
from .common import table
from .config import K_VALUES, RUNS
from .dataset import load_golden
from .level1_component import run_retriever
from retriever import CrossEncoderReranker, HybridRetriever


def _set_retriever(rag, args, mode: str):
    rag.cfg.retrieval_mode = mode
    rag.cfg.rerank = mode == "hybrid_rerank"
    rag.retriever = HybridRetriever(
        rag.vs, rag.chunks, k=args.k, fetch_k=args.fetch_k, mode=mode,
        parents=rag.parents, expand_parents=not args.no_parent_child,
        reranker=CrossEncoderReranker(args.rerank_model) if rag.cfg.rerank else None,
        mmr=getattr(args, "mmr", False),
        adaptive_context=not getattr(args, "no_adaptive_context", False),
        adaptive_margin=getattr(args, "adaptive_margin", 5.0),
        adaptive_parent_pool=getattr(args, "adaptive_parent_pool", 12),
        adaptive_candidates=getattr(args, "adaptive_candidates", 0),
        parent_window_chars=getattr(args, "parent_window_chars", 700),
        parent_window_stride=getattr(args, "parent_window_stride", 350),
    )


def main():
    ap = add_rag_args(argparse.ArgumentParser(description=__doc__,
                                              formatter_class=argparse.RawDescriptionHelpFormatter))
    ap.add_argument("--chunk-strategies", default="time_window,semantic,sentence,recursive")
    ap.add_argument("--retrieval-modes", default="dense,bm25,hybrid,hybrid_rerank")
    ap.add_argument("--ks", default="4,10")
    a = ap.parse_args()
    rows = load_golden(max_questions=a.max_questions)
    strategies = [s.strip() for s in a.chunk_strategies.split(",") if s.strip()]
    modes = [m.strip() for m in a.retrieval_modes.split(",") if m.strip()]
    ks = tuple(int(x) for x in a.ks.split(","))

    results, table_rows = {}, []
    for strategy in strategies:
        args = copy.copy(a)
        args.chunk_strategy = strategy
        args.retrieval = "hybrid"          # index once per strategy; modes are swapped in memory
        print(f"\nBuilding index: strategy={strategy} child={args.chunk_size} parent={args.parent_size} ...",
              flush=True)
        rag = build_rag(args)
        print(f"  children={len(rag.chunks)} parents={len(rag.parents)}", flush=True)
        for mode in modes:
            _set_retriever(rag, args, mode)
            t0 = time.perf_counter()
            metrics, per_q, details = run_retriever(rag, rows, ks=ks)
            elapsed = time.perf_counter() - t0
            key = f"{strategy}/{mode}"
            results[key] = {"metrics": metrics, "elapsed_s": elapsed,
                            "n_children": len(rag.chunks), "n_parents": len(rag.parents)}
            for k in ks:
                table_rows.append([
                    strategy, mode, f"k={k}",
                    metrics.get(f"l1.retriever.hit@{k}"),
                    metrics.get(f"l1.retriever.precision@{k}"),
                    metrics.get(f"l1.retriever.recall@{k}"),
                    metrics.get(f"l1.retriever.mrr@{k}"),
                    metrics.get(f"l1.retriever.ndcg@{k}"),
                    metrics.get(f"l1.retriever.dup_rate@{k}"),
                ])
            print(f"  {mode:14s} hit@{max(ks)}={metrics.get(f'l1.retriever.hit@{max(ks)}'):.3f} "
                  f"recall@{max(ks)}={metrics.get(f'l1.retriever.recall@{max(ks)}'):.3f} "
                  f"({elapsed:.1f}s)", flush=True)

    print("\nRETRIEVAL ABLATION (programmatic, no judge)\n" + table(
        table_rows, ["chunker", "retriever", "", "hit", "precision", "recall", "mrr", "ndcg", "dup_rate"]))

    run_dir = RUNS / f"{datetime.now():%Y%m%d_%H%M%S}_ablation"
    run_dir.mkdir(parents=True, exist_ok=True)
    (run_dir / "ablation.json").write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved -> {run_dir / 'ablation.json'}")
    print("Put the best 2-3 rows in your README, and run the full LLM-judge suite only for the winner.")


if __name__ == "__main__":
    main()
