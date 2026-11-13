"""LEVEL 1 - Retriever metrics. Reference-based and fully PROGRAMMATIC (no LLM, no API key, free).

Gold labels are EVIDENCE SPANS (verbatim quotes from the transcript), not chunk ids. A retrieved chunk is
"relevant" if it contains (>= 50% of the 4-grams of) at least one evidence span. Because labels are text,
they survive re-chunking - so you can change chunk_size/overlap and compare runs fairly.
"""
import math
import re


def norm_tokens(text: str):
    text = re.sub(r"\[[^\]]*\]", " ", text.lower())      # drop [music] [laughter]
    text = text.replace(">>", " ")
    return re.findall(r"[a-z0-9]+", text)


def _ngrams(tokens, n):
    return {tuple(tokens[i:i + n]) for i in range(len(tokens) - n + 1)}


def covers(chunk_text: str, evidence: str, n: int = 4, threshold: float = 0.5) -> bool:
    ev, ch = norm_tokens(evidence), norm_tokens(chunk_text)
    if len(ev) < n:
        return " ".join(ev) in " ".join(ch)
    ev_g = _ngrams(ev, n)
    return len(ev_g & _ngrams(ch, n)) / len(ev_g) >= threshold


def coverage(chunk_text: str, evidence: str, n: int = 4) -> float:
    ev, ch = norm_tokens(evidence), norm_tokens(chunk_text)
    if len(ev) < n:
        return float(" ".join(ev) in " ".join(ch))
    ev_g = _ngrams(ev, n)
    return len(ev_g & _ngrams(ch, n)) / len(ev_g)


def retrieval_metrics(retrieved_texts, evidence, k):
    top = retrieved_texts[:k]
    rel = [any(covers(t, e) for e in evidence) for t in top]
    covered = [any(covers(t, e) for t in top) for e in evidence]
    first = next((i for i, r in enumerate(rel) if r), None)
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(rel) if r)
    ideal = sum(1 / math.log2(i + 2) for i in range(min(len(evidence), k)))
    uniq = len({" ".join(norm_tokens(t)) for t in top})
    return {
        f"hit@{k}": float(any(rel)),                       # did we get ANY relevant chunk?
        f"precision@{k}": sum(rel) / k,                    # how much of what we fetched is useful?
        f"recall@{k}": sum(covered) / len(evidence),       # how many evidence spans did we cover?
        f"mrr@{k}": 1 / (first + 1) if first is not None else 0.0,   # how high is the first relevant one?
        f"ndcg@{k}": dcg / ideal if ideal else 0.0,
        f"dup_rate@{k}": 1 - uniq / len(top) if top else 0.0,        # duplicates wasting context slots
    }
