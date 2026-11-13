"""Grow the golden set faster: an LLM drafts Q/A + a VERBATIM evidence quote from a random chunk.
Drafts land in candidates.jsonl as needs_review - a human must check them before they go into golden_set.jsonl
(never grade a system with unreviewed LLM-written labels).

  python -m evals.golden_builder --n 20
"""
import argparse
import random

from pydantic import BaseModel

from .cli import add_rag_args, build_judge, build_rag
from .common import append_jsonl
from .config import CANDIDATES
from .metrics_retrieval import norm_tokens


class Draft(BaseModel):
    question: str
    reference_answer: str
    key_points: list[str]
    evidence: str


def main():
    ap = add_rag_args(argparse.ArgumentParser())
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    rag, judge = build_rag(a), build_judge(a)
    chunks = [c for c in rag.chunks if len(c.page_content) > 400]
    random.Random(a.seed).shuffle(chunks)
    kept = 0
    for c in chunks[: a.n * 2]:
        if kept >= a.n:
            break
        d = judge.ask(Draft, f"""Write ONE self-contained question about a YouTube interview that can be answered ONLY from the excerpt below.
Do not mention 'the excerpt'. Give a short reference_answer, 2-3 key_points, and `evidence`: a quote of 10-40 words copied
EXACTLY from the excerpt that contains the answer.

EXCERPT:
{c.page_content}""")
        if " ".join(norm_tokens(d.evidence)) not in " ".join(norm_tokens(c.page_content)):
            continue                                   # evidence not verbatim -> reject the draft
        append_jsonl(CANDIDATES, {"id": f"syn_{c.metadata['chunk_id']}", "type": "synthetic", "status": "needs_review",
                                  "answerable": True, "question": d.question, "reference_answer": d.reference_answer,
                                  "key_points": d.key_points, "evidence": [d.evidence]})
        kept += 1
    print(f"{kept} drafts -> {CANDIDATES} (review, edit, then move into golden_set.jsonl)")


if __name__ == "__main__":
    main()
