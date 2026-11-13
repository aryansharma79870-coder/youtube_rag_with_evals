"""Runtime budgets: request deadline, context size and output size.

These are *serving* limits, not eval settings. They exist because a free-tier retry storm can
otherwise hold one request for ten minutes, and because an unbounded prompt is an unbounded bill.

The deadline is cooperative: it is checked at every stage boundary and inside the LLM retry loop,
so no retry sleep can push past it. An in-flight HTTP call is still bounded by the provider's own
timeout (``ChatGoogleGenerativeAI(timeout=...)``).
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

from langchain_core.documents import Document


class BudgetExceeded(RuntimeError):
    """Raised when a request runs out of wall-clock budget."""

    def __init__(self, stage: str, message: str):
        super().__init__(message)
        self.stage = stage


@dataclass
class RuntimeBudget:
    max_seconds: float = 180.0
    max_context_chars: int = 24_000
    max_output_tokens: int = 800
    started_at: float = field(default_factory=time.monotonic)

    @property
    def deadline(self) -> float | None:
        if self.max_seconds is None or self.max_seconds <= 0:
            return None
        return self.started_at + float(self.max_seconds)

    def remaining_s(self) -> float:
        if self.deadline is None:
            return float("inf")
        return max(0.0, self.deadline - time.monotonic())

    def check(self, stage: str) -> None:
        if self.deadline is not None and time.monotonic() >= self.deadline:
            raise BudgetExceeded(
                stage, f"request budget of {self.max_seconds:.0f}s exceeded before {stage}"
            )

    def can_sleep(self, delay: float) -> bool:
        return self.deadline is None or time.monotonic() + max(0.0, delay) < self.deadline


def fit_docs_to_budget(docs, max_chars: int | None) -> tuple[list[Document], int, bool]:
    """Keep the highest-ranked docs that fit in ``max_chars``.

    Always returns at least one doc (truncated if a single parent is oversized), because an empty
    context turns a good answer into an unnecessary abstention.
    """
    docs = list(docs or [])
    if not docs:
        return [], 0, False
    if max_chars is None or max_chars <= 0:
        return docs, sum(len(d.page_content) for d in docs), False

    kept: list[Document] = []
    used = 0
    truncated = False
    for doc in docs:
        text = doc.page_content or ""
        if not kept and len(text) > max_chars:
            kept.append(Document(page_content=text[:max_chars], metadata=dict(doc.metadata)))
            used = max_chars
            truncated = True
            break
        if used + len(text) > max_chars:
            truncated = True
            break
        kept.append(Document(page_content=text, metadata=dict(doc.metadata)))
        used += len(text)

    if not kept:                       # only possible if max_chars <= 0 was handled above
        kept = [docs[0]]
        used = len(docs[0].page_content)
        truncated = True
    return kept, used, truncated
