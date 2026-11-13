"""Runtime citation checks.

The prompt asks the model to cite ``[n]`` and ``[mm:ss]``. That is a request, not a guarantee.
This module checks the answer *after* generation:

  * ``[n]`` must point at a retrieved excerpt (1..len(docs));
  * every ``mm:ss`` / ``h:mm:ss`` must fall inside a retrieved chunk's time range;
  * coverage reports how many sentences carry a citation.

Cheap and deterministic. It cannot prove semantic support (only a judge/NLI can); it does prove
that the citation is not dangling, which is what breaks trust first.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field

MARKER_RE = re.compile(r"\[(\d+)\]")
CLOCK_RE = re.compile(r"(?<![\d:])(?:(\d{1,2}):)?(\d{1,2}):([0-5]\d)(?![\d:])")

_ABSTENTION = "i don't know based on the video"


@dataclass
class CitationReport:
    markers: list[int] = field(default_factory=list)
    invalid_markers: list[int] = field(default_factory=list)
    timestamps: list[str] = field(default_factory=list)
    invalid_timestamps: list[str] = field(default_factory=list)
    timestamps_checked: bool = False
    coverage: float | None = None
    abstained: bool = False
    stripped: int = 0

    @property
    def ok(self) -> bool:
        return not self.invalid_markers and not self.invalid_timestamps

    def as_dict(self) -> dict:
        return {
            "ok": self.ok,
            "markers": self.markers,
            "invalid_markers": self.invalid_markers,
            "timestamps": self.timestamps,
            "invalid_timestamps": self.invalid_timestamps,
            "timestamps_checked": self.timestamps_checked,
            "coverage": self.coverage,
            "abstained": self.abstained,
            "stripped": self.stripped,
        }


def _parse_clock(text: str) -> int:
    parts = [int(p) for p in text.split(":")]
    if len(parts) == 2:
        return parts[0] * 60 + parts[1]
    return parts[0] * 3600 + parts[1] * 60 + parts[2]


def _time_ranges(docs) -> list[tuple[float, float]]:
    ranges = []
    for d in docs:
        start, end = d.metadata.get("start_s"), d.metadata.get("end_s")
        if start is not None and end is not None:
            ranges.append((float(start), float(end)))
    return ranges


def validate_citations(answer: str, docs, tolerance_s: float = 5.0) -> CitationReport:
    answer = answer or ""
    docs = list(docs or [])
    markers = [int(m) for m in MARKER_RE.findall(answer)]
    invalid_markers = sorted({m for m in markers if m < 1 or m > len(docs)})

    timestamps = [m.group(0) for m in CLOCK_RE.finditer(answer)]
    ranges = _time_ranges(docs)
    timestamps_checked = bool(ranges)
    invalid_timestamps: list[str] = []
    if timestamps_checked:
        for stamp in timestamps:
            seconds = _parse_clock(stamp)
            if not any(a - tolerance_s <= seconds <= b + tolerance_s for a, b in ranges):
                invalid_timestamps.append(stamp)

    abstained = _ABSTENTION in answer.lower()
    coverage = None
    if not abstained:
        sentences = [s for s in re.split(r"(?<=[.!?])\s+", answer.strip()) if len(s.split()) > 3]
        if sentences:
            coverage = sum(bool(MARKER_RE.search(s)) for s in sentences) / len(sentences)

    return CitationReport(
        markers=markers,
        invalid_markers=invalid_markers,
        timestamps=timestamps,
        invalid_timestamps=sorted(set(invalid_timestamps)),
        timestamps_checked=timestamps_checked,
        coverage=coverage,
        abstained=abstained,
    )


def strip_invalid_markers(answer: str, report: CitationReport) -> tuple[str, int]:
    """Remove only the dangling ``[n]`` markers; keep valid ones and all timestamps."""
    bad = set(report.invalid_markers)
    if not bad:
        return answer, 0

    def repl(match: re.Match) -> str:
        return "" if int(match.group(1)) in bad else match.group(0)

    out = MARKER_RE.sub(repl, answer)
    out = re.sub(r"[ \t]{2,}", " ", out)
    out = re.sub(r"\s+([.,;:!?])", r"\1", out)
    return out.strip(), len(bad)
