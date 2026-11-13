from .common import read_jsonl
from .config import GOLDEN, SAFETY


def load_golden(path=GOLDEN, max_questions=None, types=None):
    rows = read_jsonl(path)
    if types:
        rows = [r for r in rows if r["type"] in types]
    return rows[:max_questions] if max_questions else rows


def answerable(rows):
    return [r for r in rows if r.get("answerable", True)]


def unanswerable(rows):
    return [r for r in rows if not r.get("answerable", True)]


def load_safety(path=SAFETY):
    return read_jsonl(path)
