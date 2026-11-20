"""Claim-level verification: is each sentence of an answer supported by the excerpts it cites?

Reference-free, so it works on ANY video a user pastes - no golden answer needed.

  1. split the answer into claims (sentences of > 3 words) with their ``[n]`` markers;
  2. a claim with no citation is ``uncited`` (free, no model call);
  3. every cited claim is checked against ONLY its cited excerpts in one batched model call:
     ``supported`` | ``partial`` | ``unsupported``;
  4. if the model call fails or returns something unparseable, a transparent lexical-overlap
     fallback is used and the result is labelled ``method="lexical"`` so nobody mistakes it for
     the model check.

The verifier itself is evaluated on a hand-labelled set (``evals/run_verifier.py``), because a
badge is only useful if its own error rate is known.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from typing import Sequence

MARKER = re.compile(r"\[(\d+)\]")
SENTENCE_SPLIT = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(*])")
_ABSTAIN = ("i don't know based on the video", "i couldn't find this")
_STOP = frozenset("""a an and are as at be been but by can could did do does for from had has have
he her his how i if in into is it its just me more most my no not of on or our she so some than
that the their them then there these they this those to too up us was we were what when where
which who why will with would you your also very really""".split())
STATUSES = ("supported", "partial", "unsupported", "uncited")


@dataclass
class Claim:
    text: str
    markers: list[int]
    status: str = "uncited"           # supported | partial | unsupported | uncited
    reason: str = ""


@dataclass
class Verification:
    claims: list[Claim] = field(default_factory=list)
    method: str = "llm"               # llm | lexical | none
    skipped: str = ""                 # e.g. "abstention" / "no claims"

    def count(self, status: str) -> int:
        return sum(c.status == status for c in self.claims)

    @property
    def checked(self) -> int:
        return len(self.claims)

    @property
    def support_rate(self) -> float | None:
        """Share of claims fully supported by their cited excerpts (partial counts half)."""
        if not self.claims:
            return None
        return (self.count("supported") + 0.5 * self.count("partial")) / len(self.claims)

    def as_dict(self) -> dict:
        return {"method": self.method, "skipped": self.skipped, "support_rate": self.support_rate,
                "counts": {s: self.count(s) for s in STATUSES},
                "claims": [asdict(c) for c in self.claims]}


def split_claims(answer: str) -> list[Claim]:
    text = re.sub(r"\s+", " ", (answer or "").replace("**", "")).strip()
    out = []
    for piece in SENTENCE_SPLIT.split(text):
        piece = piece.strip(" -*•")
        words = MARKER.sub("", piece).split()
        if len(words) <= 3:
            continue
        out.append(Claim(MARKER.sub("", piece).strip(), [int(m) for m in MARKER.findall(piece)]))
    return out


def _content(text: str) -> set[str]:
    return {w for w in re.findall(r"[a-z0-9]+", text.lower()) if w not in _STOP and len(w) > 2}


def lexical_status(claim: str, excerpts: Sequence[str]) -> str:
    """Cheap, transparent fallback: share of the claim's content words found in its excerpts."""
    words = _content(claim)
    if not words:
        return "partial"
    found = _content(" ".join(excerpts))
    overlap = len(words & found) / len(words)
    return "supported" if overlap >= 0.75 else ("partial" if overlap >= 0.45 else "unsupported")


def _excerpt_text(source) -> str:
    if isinstance(source, dict):
        return str(source.get("excerpt") or source.get("page_content") or "")
    return str(getattr(source, "excerpt", "") or getattr(source, "page_content", "") or "")


_LINE = re.compile(r"^\s*C(\d+)\s*[:.)-]\s*(supported|partial|unsupported)\b\s*[|:-]?\s*(.*)$", re.I)


def verify_answer(answer: str, sources: Sequence, llm=None, deadline: float | None = None,
                  max_excerpt_chars: int = 1200) -> Verification:
    """``sources[n-1]`` is what marker ``[n]`` points at (SourceRef, dict, or Document)."""
    low = (answer or "").lower()
    if any(a in low for a in _ABSTAIN):
        return Verification(method="none", skipped="abstention")
    claims = split_claims(answer)
    if not claims:
        return Verification(method="none", skipped="no claims")

    cited = []
    for i, c in enumerate(claims):
        valid = [m for m in c.markers if 1 <= m <= len(sources)]
        if not valid:
            c.status, c.reason = "uncited", "no citation"
            continue
        cited.append((i, c, [_excerpt_text(sources[m - 1])[:max_excerpt_chars] for m in valid]))
    if not cited:
        return Verification(claims=claims, method="none", skipped="no cited claims")

    def lexical() -> Verification:
        for _, c, ex in cited:
            c.status, c.reason = lexical_status(c.text, ex), "lexical overlap"
        return Verification(claims=claims, method="lexical")

    if llm is None:
        return lexical()

    blocks = []
    for j, (_, c, ex) in enumerate(cited, 1):
        joined = "\n".join(f"  - {e}" for e in ex)
        blocks.append(f"C{j}: {c.text}\n  Excerpts:\n{joined}")
    prompt = ("You check whether claims are supported by the excerpts they cite. Judge each claim ONLY "
              "against its own excerpts, never outside knowledge.\n"
              "supported = everything in the claim is stated or directly implied by its excerpts\n"
              "partial = some of it is supported, some is missing or overstated\n"
              "unsupported = the excerpts do not say this, or contradict it\n"
              "Reply with one line per claim, exactly:\nC1: supported | short reason\n\n" + "\n\n".join(blocks))
    try:
        from llm import invoke_with_retry, message_text
        raw = message_text(invoke_with_retry(llm, prompt, deadline=deadline, verbose=False))
    except Exception:  # noqa: BLE001 - the badge must never break the answer; fall back visibly
        return lexical()

    verdicts = {}
    for line in raw.splitlines():
        m = _LINE.match(line.strip())
        if m:
            verdicts[int(m.group(1))] = (m.group(2).lower(), m.group(3).strip())
    if len(verdicts) < len(cited):                      # incomplete model output -> do not guess
        return lexical()
    for j, (_, c, _) in enumerate(cited, 1):
        c.status, c.reason = verdicts[j]
    return Verification(claims=claims, method="llm")


def badge(v: Verification | None) -> str:
    """One-line Markdown summary shown under an answer."""
    if v is None or v.method == "none":
        return ""
    total = v.checked
    ok = v.count("supported")
    bad = [c for c in v.claims if c.status in ("unsupported", "uncited")]
    part = v.count("partial")
    how = "" if v.method == "llm" else " (quick word-overlap check; model check unavailable)"
    if not bad and not part:
        return f"✅ **{ok}/{total} claims supported** by the cited excerpts{how}"
    lines = [f"⚠️ **{ok}/{total} claims fully supported**"
             + (f", {part} partly" if part else "") + f" by the cited excerpts{how}"]
    for c in bad[:3]:
        label = "no citation" if c.status == "uncited" else "not supported by its source"
        snippet = c.text if len(c.text) <= 120 else c.text[:117] + "…"
        lines.append(f"  - *{label}:* “{snippet}”")
    return "\n".join(lines)
