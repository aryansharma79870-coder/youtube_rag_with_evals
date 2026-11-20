"""Notes, lesson plans and flashcards: whole-video coverage, validated timestamps, honest failures."""
import csv
import io
import re

import pytest

from agent_tools import ToolError
from learning import (Deck, Card, coverage, deck_quality, generate_flashcards, generate_lesson_plan,
                      generate_notes, notes_quality, parse_clock, parse_lesson_plan, plan_quality,
                      timed_sections)
from tests.conftest import TOPICS, VID_A, FnLLM, write_transcript

TS = re.compile(r"^\[(\d{1,2}:\d{2}(?::\d{2})?)\]", re.M)


def section_stamps(prompt):
    body = prompt.split("Transcript part:")[-1]
    return TS.findall(body)


def notes_llm(bad_stamp="99:59"):
    def respond(prompt):
        stamps = section_stamps(prompt)
        lines = [f"- [{s}] point at {s}" for s in stamps[:4]]
        lines.append(f"- [{bad_stamp}] invented point outside this part")
        return "\n".join(lines)
    return FnLLM(respond)


@pytest.fixture
def long_corpus(transcripts, make_corpus):
    write_transcript(transcripts, VID_A, TOPICS[VID_A], repeat=250, tail_marker="FINAL_POINT")
    corpus = make_corpus()
    corpus.add_video(VID_A)
    return corpus


def test_sections_cover_the_whole_video(long_corpus):
    secs = timed_sections(long_corpus, VID_A)
    assert 1 < len(secs) <= 8
    assert secs[0].start_s == 0.0 and secs[-1].end_s >= 4500           # 250*3*6 s = 4500 s
    assert "FINAL_POINT" in secs[-1].text
    assert all(a.end_s == b.start_s for a, b in zip(secs, secs[1:]))      # contiguous, no gaps


def test_notes_keep_valid_timestamps_and_drop_invented_ones(long_corpus):
    notes = generate_notes(long_corpus, VID_A, llm=notes_llm(), title="Alpha")
    n_sections = len(timed_sections(long_corpus, VID_A))
    assert notes.dropped == n_sections                     # one invented stamp per section
    assert all(0 <= i.start_s <= notes.duration_s for i in notes.items)
    q = notes_quality(notes)
    assert q["coverage@10"] >= 0.8                         # spread over the whole video
    assert 0 < q["timestamp_validity"] < 1
    md = notes.to_markdown()
    assert md.startswith("# Notes: Alpha") and f"https://youtu.be/{VID_A}?t=" in md


def test_notes_failure_is_an_error_not_content(long_corpus):
    with pytest.raises(ToolError):
        generate_notes(long_corpus, VID_A, llm=FnLLM(lambda p: "Sorry, no notes."))
    with pytest.raises(ToolError):
        generate_notes(long_corpus, VID_A, llm=notes_llm(), video_ids=["SOMEONE_ELSE"])


PLAN = """OBJECTIVES:
- Understand AlphaTensor
- Explain protein folding
STEPS:
1. [00:00-05:00] Intro | Activity: watch and note terms | Check: What is AlphaTensor?
2. [05:00-20:00] Folding | Activity: summarise | Check: Why is folding hard?
3. [10:00-99:00] Too long step | Activity: x | Check: y
"""


def test_lesson_plan_parsing_validates_ranges_and_order():
    objectives, steps, dropped = parse_lesson_plan(PLAN, duration_s=30 * 60)
    assert objectives == ["Understand AlphaTensor", "Explain protein folding"]
    assert [s.title for s in steps] == ["Intro", "Folding"] and dropped == 1     # 99:00 is past the end
    assert steps[0].check == "What is AlphaTensor?" and steps[1].activity == "summarise"


def test_lesson_plan_end_to_end_and_quality(long_corpus):
    def respond(prompt):
        if "lesson plan" in prompt:
            return PLAN
        return "\n".join(f"- [{s}] p" for s in section_stamps(prompt)[:3])
    plan = generate_lesson_plan(long_corpus, VID_A, llm=FnLLM(respond), title="Alpha")
    q = plan_quality(plan)
    assert q["steps"] == 2 and q["in_order"] == 1.0 and q["has_checks"] == 1.0
    assert q["step_time_validity"] == pytest.approx(2 / 3)
    md = plan.to_markdown()
    assert "## Learning objectives" in md and "Check yourself: What is AlphaTensor?" in md


def test_lesson_plan_retries_once_then_fails_honestly(long_corpus):
    calls = []

    def respond(prompt):
        if "lesson plan" in prompt:
            calls.append(1)
            return "no structure here"
        return "\n".join(f"- [{s}] p" for s in section_stamps(prompt)[:2])
    with pytest.raises(ToolError):
        generate_lesson_plan(long_corpus, VID_A, llm=FnLLM(respond))
    assert len(calls) == 2


def cards_llm(prompt):
    stamps = section_stamps(prompt)
    lines = [f"Q: What happens at {s}? | A: Something | [{s}]" for s in stamps[:2]]
    lines.append(f"Q: What happens at {stamps[0]}? | A: Duplicate | [{stamps[0]}]")      # duplicate question
    lines.append("Q: Invented? | A: x | [99:59]")                                       # outside section
    lines.append("not a card line")
    return "\n".join(lines)


def test_flashcards_drop_invalid_and_duplicate_cards(long_corpus):
    deck = generate_flashcards(long_corpus, VID_A, llm=FnLLM(cards_llm), title="Alpha")
    n_sections = len(timed_sections(long_corpus, VID_A))
    assert deck.dropped == n_sections and deck.duplicates == n_sections
    q = deck_quality(deck)
    assert q["card_validity"] < 1 and 0 < q["duplicate_rate"] < 1 and q["coverage@10"] >= 0.8


def test_anki_export_is_valid_tsv_with_timestamp_links():
    deck = Deck(VID_A, "Alpha", [Card("What is X?", "It is\tY", 75.0)], 600)
    rows = list(csv.reader(io.StringIO(deck.to_anki_tsv()), delimiter="\t"))
    assert len(rows) == 1 and len(rows[0]) == 3
    front, back, tag = rows[0]
    assert front == "What is X?" and f"https://youtu.be/{VID_A}?t=75" in back and tag == f"youtube_{VID_A}"


def test_coverage_and_clock_helpers():
    assert coverage([0, 59, 61, 599], 600) == 0.3
    assert coverage([], 600) == 0.0
    assert parse_clock("1:02:03") == 3723 and parse_clock("02:03") == 123
