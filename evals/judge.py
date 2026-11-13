"""LLM-as-judge wrapper: structured output, retries, and an on-disk cache.

The cache means re-running an unchanged eval costs nothing and gives identical numbers - so a
regression diff only moves when YOUR change moves it (not because the judge felt different today).
"""
import hashlib
import json
import os
import time

from .config import CACHE_DIR, JUDGE_MODEL


class Judge:
    def __init__(self, llm=None, model=None, use_cache=True, min_interval=None, retries=None):
        self.model = model or JUDGE_MODEL
        self._llm = llm
        self.use_cache = use_cache
        self.min_interval = float(os.getenv("JUDGE_MIN_INTERVAL", "0")) if min_interval is None else min_interval
        # Network blips (DNS, VPN reconnect) are common on a laptop; be patient before giving up.
        self.retries = int(os.getenv("JUDGE_RETRIES", "7")) if retries is None else retries
        self.calls = self.cache_hits = 0
        self._path = CACHE_DIR / f"judge_cache_{self.model.replace('/', '_')}.jsonl"
        self._cache = {}
        if use_cache and self._path.exists():
            for line in self._path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    d = json.loads(line)
                    self._cache[d["k"]] = d["v"]

    def _get_llm(self):
        if self._llm is None:
            from dotenv import load_dotenv
            from langchain_google_genai import ChatGoogleGenerativeAI
            load_dotenv()
            self._llm = ChatGoogleGenerativeAI(model=self.model, temperature=0, max_retries=2)
        return self._llm

    def ask(self, schema, prompt):
        key = hashlib.sha256(f"{self.model}|{schema.__name__}|{prompt}".encode()).hexdigest()
        if self.use_cache and key in self._cache:
            self.cache_hits += 1
            return schema.model_validate_json(self._cache[key])

        structured = self._get_llm().with_structured_output(schema)
        last = None
        for attempt in range(self.retries):
            try:
                if self.min_interval:
                    time.sleep(self.min_interval)
                out = structured.invoke(prompt)
                if out is None:
                    raise ValueError("judge returned None")
                self.calls += 1
                break
            except Exception as e:                      # rate limit / malformed output -> back off and retry
                last = e
                time.sleep(min(2 ** attempt * 2, 90))
        else:
            raise RuntimeError(f"Judge failed after {self.retries} attempts: {last}")

        if self.use_cache:
            self._cache[key] = out.model_dump_json()
            CACHE_DIR.mkdir(parents=True, exist_ok=True)
            with self._path.open("a", encoding="utf-8") as f:
                f.write(json.dumps({"k": key, "v": self._cache[key]}) + "\n")
        return out
