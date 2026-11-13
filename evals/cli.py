import argparse

from .config import VIDEO_URL


def add_rag_args(p: argparse.ArgumentParser):
    p.add_argument("--label", default="run", help="name of this run, e.g. baseline_v0 / chunk500 / rerank")
    p.add_argument("--video-url", default=VIDEO_URL)
    p.add_argument("--chunk-size", type=int, default=500)
    p.add_argument("--chunk-overlap", type=int, default=100)
    p.add_argument("--chunk-strategy", default="time_window",
                   choices=["recursive", "sentence", "semantic", "time_window"],
                   help="time_window uses transcript timestamps; semantic uses embedding breakpoints")
    p.add_argument("--parent-size", type=int, default=1500)
    p.add_argument("--no-parent-child", action="store_true",
                   help="disable parent/child expansion (ablation)")
    p.add_argument("--max-seconds", type=float, default=60.0,
                   help="maximum time span for a time_window chunk")
    p.add_argument("--k", type=int, default=4)
    p.add_argument("--fetch-k", type=int, default=20,
                   help="candidates fetched from dense and BM25 before fusion/rerank")
    p.add_argument("--retrieval", default="hybrid",
                   choices=["dense", "bm25", "hybrid", "hybrid_rerank", "mmr"],
                   help="dense = old baseline; hybrid = dense+BM25 RRF; hybrid_rerank adds a cross-encoder")
    p.add_argument("--rerank-model", default="cross-encoder/ms-marco-MiniLM-L-6-v2")
    p.add_argument("--no-adaptive-context", action="store_true",
                   help="always fill k parents instead of keeping only score-close parents "
                        "(adaptive selection is on by default when parent expansion + rerank are active)")
    p.add_argument("--adaptive-margin", type=float, default=5.0,
                   help="keep parents whose best local-window rerank score is within this margin of the top parent")
    p.add_argument("--adaptive-parent-pool", type=int, default=12,
                   help="maximum unique parents scored by local windows per query")
    p.add_argument("--adaptive-candidates", type=int, default=0,
                   help="child chunks reranked before parent selection; 0 = max(4*k, 12)")
    p.add_argument("--parent-window-chars", type=int, default=700,
                   help="window size used to score each parent locally")
    p.add_argument("--parent-window-stride", type=int, default=350,
                   help="stride between scoring windows inside a parent")
    p.add_argument("--mmr", action="store_true", help="use MMR diversification for dense candidates")
    p.add_argument("--agentic", action="store_true",
                   help="enable query rewrite + CRAG chunk grading + Self-RAG groundedness verification")
    p.add_argument("--query-rewrite", action="store_true")
    p.add_argument("--crag", action="store_true", help="grade chunks and retry weak retrieval once")
    p.add_argument("--verify", action="store_true", help="verify groundedness and regenerate/abstain")
    p.add_argument("--prompt", default="v2", choices=["v0", "v1", "v2"],
                   help="v0 = original; v1 = citations; v2 = timestamps + completeness")
    p.add_argument("--persist", default="./chroma_eval", help="separate from the app's ./chroma_db")
    p.add_argument("--request-timeout", type=float, default=180.0,
                   help="wall-clock budget for one ask(); 0 disables the deadline")
    p.add_argument("--max-context-chars", type=int, default=24000,
                   help="drop lowest-ranked excerpts so the prompt stays under this size")
    p.add_argument("--max-output-tokens", type=int, default=800)
    p.add_argument("--strict-rerank", action="store_true",
                   help="fail at startup if the cross-encoder cannot load (instead of silent hybrid-only)")
    p.add_argument("--citation-policy", default="strip_invalid",
                   choices=["report", "strip_invalid", "off"],
                   help="report = flag bad [n]/[mm:ss]; strip_invalid = also remove dangling [n] markers")
    p.add_argument("--citation-tolerance", type=float, default=5.0,
                   help="seconds of slack when checking [mm:ss] against chunk time ranges")
    p.add_argument("--max-questions", type=int, help="smoke-test on the first N questions")
    p.add_argument("--judge-model", default=None)
    p.add_argument("--context", default="snippets", choices=["snippets", "chunks"],
                   help="Level-1 generator: hand-fed context = evidence quotes (default) or the best-matching real chunks")
    return p


def build_rag(args, embeddings=None, llm=None):
    from rag_pipeline import RagConfig, YouTubeRAG

    agentic = bool(getattr(args, "agentic", False))
    cfg = RagConfig(
        video_url=args.video_url,
        chunk_size=args.chunk_size,
        chunk_overlap=args.chunk_overlap,
        strategy=args.chunk_strategy,
        k=args.k,
        fetch_k=args.fetch_k,
        retrieval_mode=args.retrieval,
        expand_parents=not getattr(args, "no_parent_child", False),
        parent_size=args.parent_size,
        max_seconds=args.max_seconds,
        use_parent_child=not getattr(args, "no_parent_child", False),
        mmr=getattr(args, "mmr", False),
        adaptive_context=not getattr(args, "no_adaptive_context", False),
        adaptive_margin=getattr(args, "adaptive_margin", 5.0),
        adaptive_parent_pool=getattr(args, "adaptive_parent_pool", 12),
        adaptive_candidates=getattr(args, "adaptive_candidates", 0),
        parent_window_chars=getattr(args, "parent_window_chars", 700),
        parent_window_stride=getattr(args, "parent_window_stride", 350),
        query_rewrite=agentic or getattr(args, "query_rewrite", False),
        crag_grade=agentic or getattr(args, "crag", False),
        self_rag_verify=agentic or getattr(args, "verify", False),
        rerank=(args.retrieval == "hybrid_rerank"),
        prompt_version=args.prompt,
        persist_directory=args.persist,
        request_timeout_s=getattr(args, "request_timeout", 180.0),
        max_context_chars=getattr(args, "max_context_chars", 24_000),
        max_output_tokens=getattr(args, "max_output_tokens", 800),
        strict_rerank=getattr(args, "strict_rerank", False),
        citation_policy=getattr(args, "citation_policy", "strip_invalid"),
        citation_tolerance_s=getattr(args, "citation_tolerance", 5.0),
    )
    return YouTubeRAG(cfg, embeddings=embeddings, llm=llm)


def build_judge(args):
    from .judge import Judge
    return Judge(model=args.judge_model)
