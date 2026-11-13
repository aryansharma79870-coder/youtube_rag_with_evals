"""LEVEL 1 (generator) + LEVEL 2 (triad) metrics. Reference-FREE LLM-judge metrics.

faithfulness       claims in the answer that are supported by the context / all claims   (hallucination check)
answer_relevance   does the answer address the question (1-5 -> 0..1)
context_relevance  fraction of retrieved chunks that are relevant to the question          (retriever noise)
citation_*         are [n] markers present, valid, and do they really support the sentence
"""
import re

from pydantic import BaseModel

ABSTAIN_PATTERNS = [
    r"don'?t know", r"do not know", r"cannot answer", r"can'?t answer", r"not mentioned", r"not specified",
    r"does not (contain|say|mention|provide|include)", r"doesn'?t (contain|say|mention|provide|include)",
    r"no information", r"not (enough|sufficient) information", r"insufficient", r"not (in|covered in) the (video|context|excerpts)",
]


def is_abstention(answer: str) -> bool:
    a = answer.lower().replace("’", "'")
    return any(re.search(p, a) for p in ABSTAIN_PATTERNS)


def numbered(contexts):
    return "\n\n".join(f"[{i}] {c}" for i, c in enumerate(contexts, 1))


# ---------- schemas ----------
class ClaimVerdict(BaseModel):
    claim: str
    supported: bool


class FaithfulnessOut(BaseModel):
    claims: list[ClaimVerdict]


class RelevanceOut(BaseModel):
    reasoning: str
    score: int          # 1..5


class ChunkRel(BaseModel):
    index: int
    relevant: bool


class ContextRelOut(BaseModel):
    items: list[ChunkRel]


class CitationCheck(BaseModel):
    marker: int
    supports: bool


class CitationOut(BaseModel):
    checks: list[CitationCheck]


# ---------- metrics ----------
def faithfulness(judge, answer, contexts):
    if is_abstention(answer):
        return {"score": 1.0, "n_claims": 0, "unsupported": []}     # saying "I don't know" can't hallucinate
    out = judge.ask(FaithfulnessOut, f"""You are a strict fact-checker.
Split the ANSWER into atomic factual claims (ignore citation markers like [1]).
For each claim decide if it is FULLY supported by the CONTEXT alone. Do not use outside knowledge.

CONTEXT:
{numbered(contexts)}

ANSWER:
{answer}""")
    n = len(out.claims)
    bad = [c.claim for c in out.claims if not c.supported]
    return {"score": (n - len(bad)) / n if n else 1.0, "n_claims": n, "unsupported": bad}


def answer_relevance(judge, question, answer):
    out = judge.ask(RelevanceOut, f"""Rate how well the ANSWER addresses the QUESTION. Ignore whether it is factually correct.
5 = directly and completely addresses the question
4 = addresses it with minor gaps or minor irrelevant content
3 = partially addresses it
2 = mostly off-topic or evasive
1 = does not address it at all (or refuses without reason)
Give a one-sentence reasoning, then the integer score.

QUESTION: {question}

ANSWER: {answer}""")
    s = min(5, max(1, out.score))
    return {"score": (s - 1) / 4, "raw": s, "reasoning": out.reasoning}


def context_relevance(judge, question, contexts):
    out = judge.ask(ContextRelOut, f"""For each numbered excerpt decide if it contains information that helps answer the QUESTION.
Return one item per excerpt with its index (1-based) and relevant=true/false.

QUESTION: {question}

EXCERPTS:
{numbered(contexts)}""")
    flags = {i.index: i.relevant for i in out.items}
    rel = [flags.get(i, False) for i in range(1, len(contexts) + 1)]
    return {"score": sum(rel) / len(rel) if rel else 0.0, "per_chunk": rel}


def citation_scores(judge, answer, contexts):
    """Returns citation_validity, citation_coverage (programmatic) and citation_precision (judge)."""
    if is_abstention(answer):
        return {"validity": None, "coverage": None, "precision": None}
    markers = [int(m) for m in re.findall(r"\[(\d+)\]", answer)]
    sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if len(s.split()) > 3]
    coverage = (sum(bool(re.search(r"\[\d+\]", s)) for s in sentences) / len(sentences)) if sentences else None
    if not markers:
        return {"validity": 0.0, "coverage": coverage or 0.0, "precision": 0.0}
    valid = [m for m in markers if 1 <= m <= len(contexts)]
    validity = len(valid) / len(markers)
    precision = None
    if valid:
        out = judge.ask(CitationOut, f"""For every citation marker [n] used in the ANSWER, decide whether excerpt n really supports the sentence it is attached to.
Return one item per distinct marker.

EXCERPTS:
{numbered(contexts)}

ANSWER:
{answer}""")
        precision = sum(c.supports for c in out.checks) / len(out.checks) if out.checks else None
    return {"validity": validity, "coverage": coverage, "precision": precision}
