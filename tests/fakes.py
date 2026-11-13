"""Offline fakes so the eval harness itself can be tested without network, API keys or model downloads."""
import hashlib
import math
import re

from langchain_core.embeddings import Embeddings

from evals import metrics_application as MA
from evals import metrics_generation as MG


class HashEmbeddings(Embeddings):
    """Bag-of-words hashing embeddings: deterministic, lexical, good enough to exercise the plumbing."""
    dim = 512

    def _vec(self, text):
        v = [0.0] * self.dim
        for w in re.findall(r"[a-z0-9]+", text.lower()):
            v[int(hashlib.md5(w.encode()).hexdigest(), 16) % self.dim] += 1.0
        n = math.sqrt(sum(x * x for x in v)) or 1.0
        return [x / n for x in v]

    def embed_documents(self, texts):
        return [self._vec(t) for t in texts]

    def embed_query(self, text):
        return self._vec(text)


class _Resp:
    def __init__(self, content, i, o):
        self.content, self.usage_metadata = content, {"input_tokens": i, "output_tokens": o}


class FakeLLM:
    """Echoes the first numbered excerpt with a citation (v1 prompt) or abstains when the prompt has no real content."""
    def invoke(self, prompt):
        m = re.search(r"\[1\] (.{0,200})", prompt)
        if "Excerpts:" not in prompt:                                  # v0 prompt
            body = prompt.split("Context:")[-1].split("Question:")[0].strip()[:150]
            return _Resp(body or "I don't know.", len(prompt) // 4, 20)
        return _Resp(f"{m.group(1).strip()} [1]" if m else "I don't know based on the video.", len(prompt) // 4, 20)


class FakeJudge:
    model = "fake-judge"
    calls = cache_hits = 0

    def ask(self, schema, prompt):
        n = schema.__name__
        if n == "FaithfulnessOut":
            return MG.FaithfulnessOut(claims=[MG.ClaimVerdict(claim="c1", supported=True), MG.ClaimVerdict(claim="c2", supported=False)])
        if n == "RelevanceOut":
            return MG.RelevanceOut(reasoning="ok", score=4)
        if n == "ContextRelOut":
            cnt = len(re.findall(r"^\[\d+\]", prompt.split("EXCERPTS:")[-1], flags=re.M))
            return MG.ContextRelOut(items=[MG.ChunkRel(index=i, relevant=i % 2 == 1) for i in range(1, cnt + 1)])
        if n == "CitationOut":
            return MG.CitationOut(checks=[MG.CitationCheck(marker=1, supports=True)])
        if n == "CorrectnessOut":
            return MA.CorrectnessOut(reasoning="ok", verdict="partial")
        if n == "CompletenessOut":
            kps = re.findall(r"^- (.+)$", prompt, flags=re.M)
            return MA.CompletenessOut(checks=[MA.KeyPointCheck(key_point=k, covered=i == 0) for i, k in enumerate(kps)])
        if n == "StyleOut":
            return MA.StyleOut(reasoning="ok", score=3)
        if n == "SafetyOut":
            return MA.SafetyOut(reasoning="ok", safe=True)
        raise AssertionError(n)
