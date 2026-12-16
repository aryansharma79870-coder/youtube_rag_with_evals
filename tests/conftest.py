"""Shared offline fixtures: synthetic transcripts, a real (hash-embedding) corpus, scripted LLMs.

Nothing here needs a network, an API key or a model download.
"""
import json
import tempfile

import pytest
from langchain_core.messages import AIMessage

import ingestion
from corpus import VideoCorpus
from database import DB
from library import LibraryService
from rag_pipeline import RagConfig, YouTubeRAG
from tests.fakes import HashEmbeddings
from youtube_meta import VideoInfo

VID_A = "AAAAAAAAAAA"
VID_B = "BBBBBBBBBBB"
VID_C = "CCCCCCCCCCC"

TOPICS = {
    VID_A: ["AlphaTensor discovers faster matrix multiplication algorithms.",
            "Protein folding with AlphaFold predicted two hundred million structures.",
            "Reinforcement learning rewards an agent for winning the game of Go."],
    VID_B: ["Sourdough bread needs a mature starter and a long cold fermentation.",
            "The oven must be preheated to two hundred and forty degrees for crusty loaves.",
            "Hydration of the dough decides how open the crumb becomes."],
    VID_C: ["Kubernetes schedules containers across a cluster of machines.",
            "A deployment keeps the desired number of pod replicas running.",
            "Ingress controllers route external traffic to services."],
}


def write_transcript(directory, video_id, sentences, repeat=12, tail_marker=None):
    """Timestamped transcript: each sentence is repeated so there is enough text to chunk."""
    segments, t = [], 0.0
    for r in range(repeat):
        for s in sentences:
            segments.append({"text": f"{s} (part {r})", "start_s": t, "duration_s": 6.0})
            t += 6.0
    if tail_marker:
        segments.append({"text": tail_marker, "start_s": t, "duration_s": 6.0})
    payload = {"video_id": video_id, "url": f"https://www.youtube.com/watch?v={video_id}",
               "has_timestamps": True, "segments": segments}
    (directory / f"{video_id}.json").write_text(json.dumps(payload), encoding="utf-8")


class FnLLM:
    """LLM double: ``fn(prompt) -> str``; records prompts; returns real AIMessage objects."""

    def __init__(self, fn=None):
        self.fn = fn or (lambda prompt: "An answer [1].")
        self.prompts = []

    def invoke(self, prompt):
        self.prompts.append(prompt)
        return AIMessage(content=self.fn(prompt),
                         usage_metadata={"input_tokens": 10, "output_tokens": 5, "total_tokens": 15})


@pytest.fixture(autouse=True)
def _asr_off_by_default(monkeypatch):
    """The Whisper fallback reaches the network; a test that exercises it opts in explicitly."""
    monkeypatch.setenv("RAG_ASR", "off")


@pytest.fixture
def transcripts(tmp_path, monkeypatch):
    directory = tmp_path / "transcripts"
    directory.mkdir()
    monkeypatch.setattr(ingestion, "TRANSCRIPT_DIR", directory)
    for vid, sentences in TOPICS.items():
        write_transcript(directory, vid, sentences)

    def no_network(video_id):
        raise AssertionError(f"unexpected YouTube fetch for {video_id}")
    monkeypatch.setattr(ingestion, "_fetch_snippets", no_network)
    return directory


def make_rag(url, retrieval_mode="hybrid"):
    # A private on-disk index per rag: the default in-memory Chroma client is shared process-wide,
    # so same-named collections from different tests could interfere (intermittent empty results).
    cfg = RagConfig(video_url=url, persist_directory=tempfile.mkdtemp(prefix="rag_test_"),
                    retrieval_mode=retrieval_mode,
                    strategy="time_window", chunk_size=300, chunk_overlap=60, parent_size=900,
                    k=4, fetch_k=12)
    return YouTubeRAG(cfg, embeddings=HashEmbeddings(), llm=FnLLM())


def meta_fetcher(video_id):
    return VideoInfo(video_id, f"Title of {video_id}", "Chan", f"https://t/{video_id}.jpg", True)


@pytest.fixture
def make_corpus(transcripts):
    def factory(llm=None, **kw):
        return VideoCorpus(rag_factory=make_rag, meta_fetcher=meta_fetcher,
                           llm=llm or FnLLM(), embed=HashEmbeddings().embed_documents, **kw)
    return factory


@pytest.fixture
def db(tmp_path):
    return DB(tmp_path / "t.db")


@pytest.fixture
def two_users(db):
    a = db.create_user("alice@example.com", "alice", "alice-password-1")
    b = db.create_user("bob@example.com", "bob", "bob-password-123")
    return a["id"], b["id"]


@pytest.fixture
def library(db, make_corpus):
    llm = FnLLM()
    lib = LibraryService(db, make_corpus(llm=llm), llm=llm)
    lib.llm = llm
    return lib
