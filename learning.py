"""Learning artifacts: timestamped notes, a lesson plan, and flashcards (Anki-importable).

Design rules (same as the rest of the project):
  * the whole transcript is covered (map over bounded sections, never "first N characters");
  * every model output is parsed into typed objects and *validated*: a timestamp must fall inside
    the section it was generated from (notes, cards) or inside the video (plan steps). Invalid
    items are dropped and counted - they are never shown as if they were real;
  * failures raise ``ToolError``; nothing returns an error string as content;
  * the quality checks used by the evals live here too (``notes_quality`` etc.), so the app and
    the eval harness measure exactly the same thing.
"""
from __future__ import annotations

import csv
import io
import re
from dataclasses import asdict, dataclass, field
from typing import Sequence

from agent_tools import ToolError, _ask, _llm_or_default, split_transcript

_TS = r"(\d{1,2}:\d{2}(?::\d{2})?)"
NOTE_RE = re.compile(rf"^\s*[-*•]?\s*\[?{_TS}\]?\s*[-:–]?\s*(.+)$")
STEP_RE = re.compile(rf"^\s*\d+[.)]\s*\[?{_TS}\s*[-–]\s*{_TS}\]?\s*(.+)$")
CARD_RE = re.compile(rf"^\s*Q\s*:\s*(.+?)\s*\|\s*A\s*:\s*(.+?)\s*\|\s*\[?{_TS}\]?\s*$", re.I)
TOLERANCE_S = 10.0


def parse_clock(text: str) -> int:
    parts = [int(p) for p in text.split(":")]
    return parts[0] * 60 + parts[1] if len(parts) == 2 else parts[0] * 3600 + parts[1] * 60 + parts[2]


def clock(seconds: float) -> str:
    s = max(0, int(seconds))
    h, rem = divmod(s, 3600)
    m, sec = divmod(rem, 60)
    return f"{h}:{m:02d}:{sec:02d}" if h else f"{m:02d}:{sec:02d}"


def link(video_id: str, seconds: float) -> str:
    return f"https://youtu.be/{video_id}?t={max(0, int(seconds))}"


@dataclass
class Section:
    start_s: float
    end_s: float
    text: str            # "[mm:ss] ..." lines


def timed_sections(corpus, video_id: str, max_sections: int = 8) -> list[Section]:
    """The full transcript as <= ``max_sections`` contiguous, timed sections."""
    try:
        blocks = corpus.timed_transcript(video_id)
    except KeyError as exc:
        raise ToolError(f"Video {video_id} is not in your library.") from exc
    if not blocks:
        raise ToolError(f"The transcript for {video_id} is empty.")
    lines = [f"[{clock(t)}] {txt}" for t, txt in blocks]
    starts = {line: t for line, (t, _) in zip(lines, blocks)}
    out = []
    groups = split_transcript(lines, max_sections=max_sections)
    for gi, g in enumerate(groups):
        glines = g.split("\n")
        start = starts[glines[0]]
        nxt = starts[groups[gi + 1].split("\n")[0]] if gi + 1 < len(groups) else blocks[-1][0] + 60
        out.append(Section(start, nxt, g))
    return out


# ------------------------------------------------------------------ notes
@dataclass
class NoteItem:
    start_s: float
    text: str


@dataclass
class Notes:
    video_id: str
    title: str
    items: list[NoteItem]
    duration_s: float
    dropped: int = 0          # items with a timestamp outside their section, or unparseable

    def to_markdown(self) -> str:
        lines = [f"# Notes: {self.title}", "", f"Source: https://youtu.be/{self.video_id}", ""]
        lines += [f"- [{clock(i.start_s)}]({link(self.video_id, i.start_s)}) {i.text}" for i in self.items]
        return "\n".join(lines) + "\n"


def generate_notes(corpus, video_id: str, llm=None, title: str = "", deadline: float | None = None,
                   video_ids: Sequence[str] | None = None) -> Notes:
    if video_ids is not None and video_id not in video_ids:
        raise ToolError(f"Video {video_id} is not in your library.")
    sections = timed_sections(corpus, video_id)
    llm = _llm_or_default(llm)
    items, dropped = [], 0
    for sec in sections:
        raw = _ask(llm, "Write concise study notes for this part of a video transcript. One note per line, "
                        "formatted EXACTLY as:\n- [mm:ss] note\nUse the timestamp of the transcript line the "
                        "note comes from. Use only the transcript; 4 to 8 notes.\n\nTranscript part:\n" + sec.text,
                   deadline)
        for line in raw.splitlines():
            m = NOTE_RE.match(line.strip())
            if not m:
                continue
            t = parse_clock(m.group(1))
            if sec.start_s - TOLERANCE_S <= t <= sec.end_s + TOLERANCE_S:
                items.append(NoteItem(float(t), m.group(2).strip()))
            else:
                dropped += 1
    if not items:
        raise ToolError("The model did not return any usable notes. Please try again.")
    items.sort(key=lambda i: i.start_s)
    return Notes(video_id, title or video_id, items, sections[-1].end_s, dropped)


# ------------------------------------------------------------------ lesson plan
@dataclass
class LessonStep:
    start_s: float
    end_s: float
    title: str
    activity: str
    check: str


@dataclass
class LessonPlan:
    video_id: str
    title: str
    objectives: list[str]
    steps: list[LessonStep]
    duration_s: float
    dropped: int = 0

    @property
    def minutes(self) -> int:
        return max(1, round(sum(s.end_s - s.start_s for s in self.steps) / 60))

    def to_markdown(self) -> str:
        lines = [f"# Lesson plan: {self.title}", "", f"Source: https://youtu.be/{self.video_id}  ",
                 f"Watching time: ~{self.minutes} min", "", "## Learning objectives"]
        lines += [f"- {o}" for o in self.objectives] + ["", "## Steps"]
        for i, s in enumerate(self.steps, 1):
            lines.append(f"{i}. **[{clock(s.start_s)}-{clock(s.end_s)}]({link(self.video_id, s.start_s)}) {s.title}**")
            if s.activity:
                lines.append(f"   - Activity: {s.activity}")
            if s.check:
                lines.append(f"   - Check yourself: {s.check}")
        return "\n".join(lines) + "\n"


def parse_lesson_plan(text: str, duration_s: float) -> tuple[list[str], list[LessonStep], int]:
    objectives, steps, dropped, mode = [], [], 0, None
    for raw in (text or "").splitlines():
        line = raw.strip().replace("**", "")
        if not line:
            continue
        upper = line.upper().rstrip(":")
        if upper.startswith("OBJECTIVES"):
            mode = "obj"
            continue
        if upper.startswith("STEPS"):
            mode = "steps"
            continue
        if mode == "obj" and line[:1] in "-*•":
            objectives.append(line.lstrip("-*• ").strip())
        elif mode == "steps":
            m = STEP_RE.match(line)
            if not m:
                continue
            start, end = parse_clock(m.group(1)), parse_clock(m.group(2))
            parts = [p.strip() for p in m.group(3).split("|")]
            title = parts[0]
            activity = next((p.split(":", 1)[1].strip() for p in parts[1:] if p.lower().startswith("activity")), "")
            check = next((p.split(":", 1)[1].strip() for p in parts[1:] if p.lower().startswith("check")), "")
            if 0 <= start < end <= duration_s + TOLERANCE_S and title:
                steps.append(LessonStep(float(start), float(end), title, activity, check))
            else:
                dropped += 1
    return objectives, steps, dropped


def generate_lesson_plan(corpus, video_id: str, llm=None, title: str = "", notes: Notes | None = None,
                         deadline: float | None = None, video_ids: Sequence[str] | None = None) -> LessonPlan:
    notes = notes or generate_notes(corpus, video_id, llm, title, deadline, video_ids)
    llm = _llm_or_default(llm)
    material = "\n".join(f"[{clock(i.start_s)}] {i.text}" for i in notes.items)
    prompt = ("Turn these timestamped notes (covering a whole video) into a lesson plan. Format EXACTLY:\n"
              "OBJECTIVES:\n- objective\nSTEPS:\n1. [mm:ss-mm:ss] Step title | Activity: what to do | "
              "Check: one question to test yourself\n"
              f"Use 3-8 steps in video order; time ranges must lie between 00:00 and {clock(notes.duration_s)}. "
              "Use only the notes.\n\nNotes:\n" + material)
    objectives, steps, dropped = parse_lesson_plan(_ask(llm, prompt, deadline), notes.duration_s)
    if not steps:
        objectives, steps, dropped2 = parse_lesson_plan(
            _ask(llm, prompt + "\n\nReturn ONLY the OBJECTIVES and STEPS sections in the exact format.", deadline),
            notes.duration_s)
        dropped += dropped2
    if not steps:
        raise ToolError("The model did not return a usable lesson plan. Please try again.")
    steps.sort(key=lambda s: s.start_s)
    return LessonPlan(video_id, notes.title, objectives, steps, notes.duration_s, dropped)


# ------------------------------------------------------------------ flashcards
@dataclass
class Card:
    front: str
    back: str
    start_s: float


@dataclass
class Deck:
    video_id: str
    title: str
    cards: list[Card]
    duration_s: float
    dropped: int = 0
    duplicates: int = 0

    def to_anki_tsv(self) -> str:
        """Tab-separated front/back/tags: File > Import in Anki maps the columns directly."""
        buf = io.StringIO()
        writer = csv.writer(buf, delimiter="\t", lineterminator="\n")
        tag = "youtube_" + re.sub(r"[^A-Za-z0-9_]", "_", self.video_id)
        for c in self.cards:
            back = f'{c.back}<br><a href="{link(self.video_id, c.start_s)}">{clock(c.start_s)}</a>'
            writer.writerow([c.front, back, tag])
        return buf.getvalue()

    def to_markdown(self) -> str:
        lines = [f"# Flashcards: {self.title}", ""]
        for i, c in enumerate(self.cards, 1):
            lines += [f"**{i}. {c.front}**", f"{c.back} ([{clock(c.start_s)}]({link(self.video_id, c.start_s)}))", ""]
        return "\n".join(lines)


def _norm(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]", "", text.lower()).strip()


def generate_flashcards(corpus, video_id: str, llm=None, title: str = "", per_section: int = 3,
                        deadline: float | None = None, video_ids: Sequence[str] | None = None) -> Deck:
    if video_ids is not None and video_id not in video_ids:
        raise ToolError(f"Video {video_id} is not in your library.")
    sections = timed_sections(corpus, video_id)
    llm = _llm_or_default(llm)
    cards, seen, dropped, dupes = [], set(), 0, 0
    for sec in sections:
        raw = _ask(llm, f"Write {per_section} flashcards from this part of a video transcript. One per line, "
                        "EXACTLY:\nQ: question | A: short answer | [mm:ss]\nThe timestamp is where the answer is "
                        "said. Use only the transcript.\n\nTranscript part:\n" + sec.text, deadline)
        for line in raw.splitlines():
            m = CARD_RE.match(line.strip())
            if not m:
                continue
            t = parse_clock(m.group(3))
            if not (sec.start_s - TOLERANCE_S <= t <= sec.end_s + TOLERANCE_S):
                dropped += 1
                continue
            key = _norm(m.group(1))
            if key in seen:
                dupes += 1
                continue
            seen.add(key)
            cards.append(Card(m.group(1).strip(), m.group(2).strip(), float(t)))
    if not cards:
        raise ToolError("The model did not return any valid flashcards. Please try again.")
    cards.sort(key=lambda c: c.start_s)
    return Deck(video_id, title or video_id, cards, sections[-1].end_s, dropped, dupes)


# ------------------------------------------------------------------ quality checks (shared with evals)
def coverage(times: Sequence[float], duration_s: float, buckets: int = 10) -> float:
    """Fraction of equal time buckets (default deciles) of the video containing >=1 item."""
    if not times or duration_s <= 0:
        return 0.0
    hit = {min(buckets - 1, int(t / duration_s * buckets)) for t in times if 0 <= t <= duration_s + TOLERANCE_S}
    return len(hit) / buckets


def notes_quality(notes: Notes) -> dict:
    total = len(notes.items) + notes.dropped
    return {"items": len(notes.items),
            "timestamp_validity": len(notes.items) / total if total else 0.0,
            "coverage@10": coverage([i.start_s for i in notes.items], notes.duration_s)}


def plan_quality(plan: LessonPlan) -> dict:
    total = len(plan.steps) + plan.dropped
    ordered = all(a.start_s <= b.start_s for a, b in zip(plan.steps, plan.steps[1:]))
    return {"steps": len(plan.steps), "objectives": len(plan.objectives),
            "step_time_validity": len(plan.steps) / total if total else 0.0,
            "in_order": float(ordered),
            "has_checks": sum(bool(s.check) for s in plan.steps) / len(plan.steps) if plan.steps else 0.0,
            "coverage@10": coverage([s.start_s for s in plan.steps], plan.duration_s)}


def deck_quality(deck: Deck) -> dict:
    total = len(deck.cards) + deck.dropped + deck.duplicates
    return {"cards": len(deck.cards),
            "card_validity": len(deck.cards) / (len(deck.cards) + deck.dropped) if deck.cards or deck.dropped else 0.0,
            "duplicate_rate": deck.duplicates / total if total else 0.0,
            "coverage@10": coverage([c.start_s for c in deck.cards], deck.duration_s)}


def to_dict(obj) -> dict:
    return asdict(obj)
