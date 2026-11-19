"""LLM factory + a retry wrapper that understands free-tier rate limits.

Gemini's free tier is ~15 requests/minute. A single 429 used to abort an entire eval run, even
after earlier levels had finished. `invoke_with_retry` makes transient failures (429, quota,
timeout, 5xx) wait and retry instead of crashing the run. Non-transient errors still raise
immediately, so real bugs are not hidden.
"""
import os
import re
import time
from functools import lru_cache

from dotenv import load_dotenv

load_dotenv()   # reads .env  ->  put GOOGLE_API_KEY=... there (Gemini needs it, not OPENAI_API_KEY)

# Substrings that indicate a transient/retryable failure.
_RETRYABLE = (
    "429", "resource_exhausted", "quota", "rate limit", "rate_limit",
    "deadline exceeded", "timed out", "timeout", "temporarily unavailable",
    "502", "503", "504", "500", "unavailable", "overloaded", "connection reset",
    "connection aborted", "winerror 10053", "winerror 10054",
    # DNS / local network blips (e.g. laptop sleeping, VPN reconnect)
    "getaddrinfo", "name or service not known", "nodename nor servname",
    "temporary failure in name resolution", "no address associated",
    "name resolution",
)


def message_text(resp) -> str:
    """Return the plain text of whatever an LLM call produced.

    ``invoke_with_retry`` returns a LangChain message, not a string. Gemini messages may carry
    ``content`` as a str or as a list of parts (str or ``{"type": "text", "text": ...}`` dicts).
    """
    if resp is None:
        return ""
    content = resp if isinstance(resp, (str, list)) else getattr(resp, "content", resp)
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for part in content:
            if isinstance(part, str):
                parts.append(part)
            elif isinstance(part, dict) and isinstance(part.get("text"), str):
                parts.append(part["text"])
        return "".join(parts)
    return str(content)


def is_retryable(exc: BaseException) -> bool:
    text = f"{type(exc).__name__} {exc}".lower()
    return any(marker in text for marker in _RETRYABLE)


def _retry_after(exc: BaseException) -> float | None:
    """Honour the server's 'Please retry in 29.2s' hint when it is present."""
    m = re.search(r"retry in ([0-9.]+)\s*s", str(exc), re.I)
    if m:
        return min(float(m.group(1)) + 1.0, 120.0)
    return None


def invoke_with_retry(llm, prompt, retries: int = 6, verbose: bool = True,
                      deadline: float | None = None):
    """Invoke an LLM, waiting out rate limits / transient errors instead of failing the run.

    ``deadline`` is an absolute ``time.monotonic()`` value. Retries never sleep past it: a request
    with a 60 s budget fails in 60 s instead of waiting 43 s + 43 s + ... and holding the user.
    """
    from budget import BudgetExceeded

    last = None
    for attempt in range(retries):
        if deadline is not None and time.monotonic() >= deadline:
            raise BudgetExceeded("llm", "request deadline reached before the LLM call")
        try:
            return llm.invoke(prompt)
        except Exception as exc:  # noqa: BLE001 - we re-raise unless it is transient
            last = exc
            if attempt == retries - 1 or not is_retryable(exc):
                raise
            delay = _retry_after(exc) or min(2 ** attempt * 2, 60)
            if deadline is not None and time.monotonic() + delay >= deadline:
                raise BudgetExceeded(
                    "llm", f"retry needs {delay:.0f}s but the request deadline is too close"
                ) from exc
            if verbose:
                print(f"[llm] transient error ({type(exc).__name__}); retrying in {delay:.0f}s "
                      f"[{attempt + 1}/{retries - 1}]", flush=True)
            time.sleep(delay)
    raise last  # pragma: no cover - loop either returns or raises


@lru_cache(maxsize=16)
def get_llm(model=None, temperature=0, max_output_tokens=None, timeout=None):
    from langchain_google_genai import ChatGoogleGenerativeAI

    return ChatGoogleGenerativeAI(model=model or os.getenv("GEN_MODEL", "gemini-3.1-flash-lite"),
                                  temperature=temperature,
                                  max_output_tokens=max_output_tokens,
                                  timeout=timeout,
                                  max_retries=2)


def __getattr__(name):            # keeps `from llm import llm` working
    if name == "llm":
        return get_llm()
    raise AttributeError(name)


if __name__ == "__main__":
    print(get_llm().invoke("What is RAG in one sentence?").content)
