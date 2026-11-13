"""Tests for the advanced retrieval/chunking additions (all offline, no API key)."""
from langchain_core.documents import Document

from ingestion import get_transcript
from prompts import build_prompt
from rag_pipeline import RagConfig, YouTubeRAG
from retriever import BM25Index, HybridRetriever, reciprocal_rank_fusion
from splitting import build_parent_child_chunks, split_documents
from tests.fakes import HashEmbeddings, FakeLLM
from vectorstore import create_vectorstore

URL = "https://www.youtube.com/watch?v=C0gErQtnNFE"


def test_time_window_chunks_keep_timestamps():
    doc = get_transcript(URL)[0]
    chunks = split_documents([doc], chunk_size=500, chunk_overlap=100, strategy="time_window")
    assert len(chunks) > 10
    timed = [c for c in chunks if c.metadata.get("start_s") is not None]
    assert timed, "time_window chunking should preserve transcript timestamps"
    assert any(c.metadata.get("timestamp") for c in timed)


def test_parent_child_chunks_are_linked():
    doc = get_transcript(URL)[0]
    children, parents = build_parent_child_chunks([doc], child_size=500, child_overlap=100,
                                                  parent_size=1500, strategy="time_window")
    assert children and parents
    parent_ids = {p.metadata["parent_id"] for p in parents}
    assert all(c.metadata.get("parent_id") in parent_ids for c in children)
    one_parent = parents[0]
    assert set(one_parent.metadata["child_ids"]) <= {c.metadata["chunk_id"] for c in children}


def test_parent_expansion_returns_larger_context():
    rag = YouTubeRAG(RagConfig(video_url=URL, persist_directory=None, chunk_size=500,
                               strategy="time_window", retrieval_mode="hybrid", rerank=False),
                     embeddings=HashEmbeddings(), llm=FakeLLM())
    docs = rag.retrieve("What is AlphaTensor and why does it matter?", k=4)
    assert docs
    assert all(d.metadata.get("chunk_strategy") == "parent" for d in docs)
    assert all(d.metadata.get("parent_id") for d in docs)


def test_bm25_finds_exact_terms_that_dense_can_miss():
    docs = [
        Document(page_content="AlphaTensor finds new algorithms for matrix multiplication."),
        Document(page_content="The nuclear pore complex is a gateway into the nucleus."),
        Document(page_content="SynthID digitally watermarks generated images."),
    ]
    hits = BM25Index(docs).search("AlphaTensor matrix multiplication", k=2)
    assert hits and "AlphaTensor" in hits[0].page_content


def test_rrf_prefers_a_document_ranked_well_by_both_retrievers():
    a = Document(page_content="a", metadata={"chunk_id": "a"})
    b = Document(page_content="b", metadata={"chunk_id": "b"})
    c = Document(page_content="c", metadata={"chunk_id": "c"})
    fused = reciprocal_rank_fusion([[a, b], [a, c]], k=60)
    assert fused[0].metadata["chunk_id"] == "a"


def test_v2_prompt_includes_timestamp_and_citation_rules():
    doc = Document(page_content="The match ended 4-1.", metadata={"start_s": 90, "end_s": 120})
    prompt = build_prompt("What was the result?", [doc], version="v2")
    assert "[1] (01:30-02:00)" in prompt
    assert "cite" in prompt.lower()
    assert "I don't know based on the video." in prompt


def test_vectorstore_rebuilds_when_chunk_set_changes():
    old = [Document(page_content="old one", metadata={"chunk_id": "x-1"}),
           Document(page_content="old two", metadata={"chunk_id": "x-2"})]
    vs = create_vectorstore(old, collection_name="unit_rebuild", persist_directory=None,
                            embedding=HashEmbeddings())
    assert vs._collection.count() == 2
    new = [Document(page_content="new one", metadata={"chunk_id": "y-1"})]
    vs2 = create_vectorstore(new, collection_name="unit_rebuild", persist_directory=None,
                             embedding=HashEmbeddings())
    assert vs2._collection.count() == 1


def test_invoke_with_retry_survives_a_rate_limit(monkeypatch):
    import llm as llm_mod

    calls = {"n": 0}

    class Flaky:
        def invoke(self, prompt):
            calls["n"] += 1
            if calls["n"] < 3:
                raise RuntimeError("429 RESOURCE_EXHAUSTED, please retry in 0.01s")
            return "ok"

    monkeypatch.setattr(llm_mod.time, "sleep", lambda _s: None)
    assert llm_mod.invoke_with_retry(Flaky(), "q", retries=5) == "ok"
    assert calls["n"] == 3


def test_invoke_with_retry_does_not_hide_real_errors():
    import pytest
    import llm as llm_mod

    class Broken:
        def invoke(self, prompt):
            raise ValueError("bad prompt schema")

    with pytest.raises(ValueError):
        llm_mod.invoke_with_retry(Broken(), "q", retries=3)


def test_dns_and_socket_blips_are_retryable():
    import llm as llm_mod

    assert llm_mod.is_retryable(OSError("[Errno 11001] getaddrinfo failed"))
    assert llm_mod.is_retryable(ConnectionResetError("[WinError 10053] connection aborted"))
    assert not llm_mod.is_retryable(ValueError("bad prompt schema"))
