"""Guards the dataset: every evidence quote must exist in the cached transcript AND survive chunking."""
from evals.dataset import answerable, load_golden
from evals.metrics_retrieval import covers, norm_tokens
from ingestion import get_transcript
from splitting import split_documents

URL = "https://www.youtube.com/watch?v=C0gErQtnNFE"


def test_evidence_is_verbatim_in_transcript():
    text = " ".join(norm_tokens(get_transcript(URL)[0].page_content))
    for r in answerable(load_golden()):
        for e in r["evidence"]:
            assert " ".join(norm_tokens(e)) in text, (r["id"], e)


def test_every_evidence_span_is_coverable_by_some_chunk():
    for size, overlap in [(800, 150), (500, 100)]:
        chunks = split_documents(get_transcript(URL), size, overlap)
        for r in answerable(load_golden()):
            for e in r["evidence"]:
                assert any(covers(c.page_content, e) for c in chunks), (size, r["id"], e)


def test_schema():
    for r in load_golden():
        assert {"id", "question", "reference_answer", "key_points", "evidence", "answerable"} <= set(r)
        if r["answerable"]:
            assert r["evidence"] and r["key_points"]
