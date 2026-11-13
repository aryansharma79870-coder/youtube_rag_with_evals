"""LEVEL 1 - COMPONENT. Test each part in isolation, bottom-up.

Retriever : gold labels = evidence spans            -> programmatic, reference-based (free, no API key)
Generator : hand-fed GOLDEN context, no retriever   -> reference-free LLM-judge (faithfulness, relevance, citations)
"""
from langchain_core.documents import Document

from .common import avg_by_key, table
from .config import K_VALUES
from .dataset import answerable, unanswerable
from .metrics_generation import answer_relevance, citation_scores, faithfulness, is_abstention
from .metrics_retrieval import coverage, retrieval_metrics


# ------------------------------------------------------------------ retriever
def run_retriever(rag, rows, ks=K_VALUES):
    kmax = max(ks)
    per_q, details = {}, []
    for r in answerable(rows):
        # Evaluate the indexed child chunks, not the expanded parents: this is the fair
        # comparison when chunk_size / strategy changes.
        try:
            docs = rag.retrieve(r["question"], k=kmax, expand_parents=False)
        except TypeError:
            docs = rag.retrieve(r["question"], k=kmax)
        texts = [d.page_content for d in docs]
        m = {}
        for k in ks:
            m.update(retrieval_metrics(texts, r["evidence"], k))
        per_q[r["id"]] = {f"l1.retriever.{name}": v for name, v in m.items()}
        details.append({
            "id": r["id"], "question": r["question"],
            "strategy": getattr(getattr(rag, "cfg", None), "strategy", None),
            "retrieval_mode": getattr(getattr(rag, "cfg", None), "retrieval_mode", None),
            "retrieved": [{"chunk_id": d.metadata.get("chunk_id"),
                           "timestamp": d.metadata.get("timestamp"),
                           "best_evidence_coverage": round(max(coverage(d.page_content, e) for e in r["evidence"]), 2)}
                          for d in docs],
        })
    names = sorted({n for v in per_q.values() for n in v})
    metrics = {n: sum(v[n] for v in per_q.values()) / len(per_q) for n in names}
    return metrics, per_q, details


def print_retriever(metrics, ks=K_VALUES):
    rows = [[f"k={k}"] + [metrics.get(f"l1.retriever.{n}@{k}") for n in
                         ("hit", "precision", "recall", "mrr", "ndcg", "dup_rate")] for k in ks]
    print("\nLEVEL 1 - RETRIEVER (programmatic)\n" + table(rows, ["", "hit", "precision", "recall", "mrr", "ndcg", "dup_rate"]))


# ------------------------------------------------------------------ generator
def golden_docs(rag, row, mode="snippets"):
    if mode == "chunks":
        picked = {}
        for e in row["evidence"]:
            best = max(rag.chunks, key=lambda c: coverage(c.page_content, e))
            picked[best.metadata["chunk_id"]] = best
        return list(picked.values())
    return [Document(page_content=e) for e in row["evidence"]]


def run_generator(rag, judge, rows, prompt_version=None, mode="snippets"):
    per_q, details = {}, []
    ans_rows = answerable(rows)
    total = len(ans_rows)
    print(f"\nEvaluating Generator on {total} questions (with golden context)...", flush=True)
    for i, r in enumerate(ans_rows, 1):
        print(f"\n  [{i}/{total}] {r['id']}: {r['question'][:65]}...", flush=True)
        docs = golden_docs(rag, r, mode)                       # perfect context -> only the generator can fail
        print("      Generating answer...", end="", flush=True)
        out = rag.generate(r["question"], docs, prompt_version)
        print(" done.", flush=True)

        ctx = [d.page_content for d in docs]
        print("      Judging faithfulness...", end="", flush=True)
        f = faithfulness(judge, out.text, ctx)
        print(f" done ({f['score']:.2f}).", flush=True)

        print("      Judging relevance...", end="", flush=True)
        a = answer_relevance(judge, r["question"], out.text)
        print(f" done ({a['score']:.2f}).", flush=True)

        print("      Judging citations...", end="", flush=True)
        c = citation_scores(judge, out.text, ctx)
        print(f" done (validity={c['validity']:.2f}).", flush=True)

        per_q[r["id"]] = {
            "l1.generator.faithfulness": f["score"],
            "l1.generator.answer_relevance": a["score"],
            "l1.generator.citation_validity": c["validity"],
            "l1.generator.citation_coverage": c["coverage"],
            "l1.generator.citation_precision": c["precision"],
            "l1.generator.false_abstain": float(is_abstention(out.text)),   # had the answer, said "I don't know"
        }
        details.append({"id": r["id"], "question": r["question"], "answer": out.text, "unsupported_claims": f["unsupported"]})

    # unanswerable questions + irrelevant context -> the generator MUST abstain
    distractors = rag.chunks[:2]
    abst = []
    unans_rows = unanswerable(rows)
    if unans_rows:
        print(f"\n  Evaluating {len(unans_rows)} unanswerable questions (abstention check)...", flush=True)
    for r in unans_rows:
        out = rag.generate(r["question"], distractors, prompt_version)
        ok = is_abstention(out.text)
        abst.append(float(ok))
        per_q[r["id"]] = {"l1.generator.abstain_on_unanswerable": float(ok)}
        details.append({"id": r["id"], "question": r["question"], "answer": out.text, "abstained": ok})

    keys = ["faithfulness", "answer_relevance", "citation_validity", "citation_coverage",
            "citation_precision", "false_abstain", "abstain_on_unanswerable"]
    metrics = {k: v for k, v in avg_by_key(per_q, "l1.generator", keys).items() if v is not None}
    return metrics, per_q, details


def print_generator(metrics):
    rows = [[k.replace("l1.generator.", ""), v] for k, v in metrics.items() if k.startswith("l1.generator.")]
    print("\nLEVEL 1 - GENERATOR on golden context (LLM-judge)\n" + table(rows, ["metric", "score"]))


