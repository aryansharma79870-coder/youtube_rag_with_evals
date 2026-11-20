"""H4: globally comparable multi-video retrieval, MMR with real embeddings, safe fallback."""
from langchain_core.documents import Document

from multivideo import GlobalRetriever, mmr_select, similarity_matrix
from tests.conftest import VID_A, VID_B, VID_C, make_rag
from tests.fakes import HashEmbeddings


def _docs(*texts):
    return [Document(page_content=t, metadata={"chunk_id": f"c{i}"}) for i, t in enumerate(texts)]


def test_single_video_scope_delegates_to_the_evaluated_retriever(make_corpus):
    corpus = make_corpus()
    corpus.add_video(VID_A)
    direct = corpus._rags[VID_A].retrieve("matrix multiplication", k=3)
    via = corpus.search("matrix multiplication", k=3, video_ids=[VID_A])
    assert [h.doc.page_content for h in via] == [d.page_content for d in direct]
    assert all(h.video_id == VID_A and h.video_title for h in via)


def test_multi_video_search_ranks_the_right_video_first_and_labels_provenance(make_corpus):
    corpus = make_corpus()
    for vid in (VID_A, VID_B, VID_C):
        corpus.add_video(vid)
    hits = corpus.search("how long should sourdough ferment in the cold", k=4,
                         video_ids=[VID_A, VID_B, VID_C])
    assert hits and hits[0].video_id == VID_B
    for h in hits:
        assert h.doc.metadata["video_id"] == h.video_id
        assert h.video_title == f"Title of {h.video_id}"
        assert h.doc.metadata["chunk_strategy"] == "parent"


def test_scope_is_respected_in_multi_video_search(make_corpus):
    corpus = make_corpus()
    for vid in (VID_A, VID_B, VID_C):
        corpus.add_video(vid)
    hits = corpus.search("sourdough starter fermentation", k=6, video_ids=[VID_A, VID_C])
    assert hits and VID_B not in {h.video_id for h in hits}


def test_irrelevant_videos_do_not_crowd_out_the_relevant_one(make_corpus):
    """Old behaviour: per-video RRF gave every video's rank-1 chunk the same score."""
    corpus = make_corpus()
    for vid in (VID_A, VID_B, VID_C):
        corpus.add_video(vid)
    hits = corpus.search("kubernetes pod replicas deployment", k=3, video_ids=[VID_A, VID_B, VID_C])
    assert hits[0].video_id == VID_C
    assert sum(h.video_id == VID_C for h in hits) >= 1


def test_global_bm25_index_is_cached_per_scope(make_corpus):
    corpus = make_corpus()
    for vid in (VID_A, VID_B):
        corpus.add_video(vid)
    corpus.search("alphatensor", k=2, video_ids=[VID_A, VID_B])
    corpus.search("starter", k=2, video_ids=[VID_B, VID_A])
    assert len(corpus._retriever._bm25) == 1


# ------------------------------------------------------------------ MMR
def test_mmr_uses_real_embeddings_to_avoid_near_duplicates():
    docs = _docs("alpha beta gamma delta epsilon", "alpha beta gamma delta epsilon again",
                 "completely different kubernetes pods")
    cands = [("v1", docs[0], 1.0), ("v1", docs[1], 0.95), ("v2", docs[2], 0.9)]
    picked = mmr_select(cands, k=2, lambda_param=0.5, embed=HashEmbeddings().embed_documents)
    assert [d.page_content for _, d, _ in picked] == [docs[0].page_content, docs[2].page_content]


def test_mmr_falls_back_to_jaccard_when_embeddings_fail():
    def broken(_):
        raise RuntimeError("model unavailable")
    docs = _docs("one two three four five six", "one two three four five six seven", "totally unrelated words here")
    sim = similarity_matrix(docs, broken)
    assert sim[0][1] > sim[0][2] and sim[0][0] == 1.0
    picked = mmr_select([("a", docs[0], 1.0), ("a", docs[1], 0.9), ("b", docs[2], 0.8)], k=2,
                        lambda_param=0.5, embed=broken)
    assert picked[1][1] is docs[2]


def test_mmr_handles_flat_scores_and_small_pools():
    docs = _docs("a b c d e", "f g h i j")
    flat = mmr_select([("a", docs[0], 0.016), ("b", docs[1], 0.016)], k=5)
    assert len(flat) == 2
    assert mmr_select([], k=3) == []


def test_balanced_search_gives_every_video_a_share(make_corpus):
    """Comparison questions: a global ranking can hand every slot to one video."""
    corpus = make_corpus()
    for vid in (VID_A, VID_B, VID_C):
        corpus.add_video(vid)
    q = "kubernetes pods sourdough starter matrix multiplication"
    balanced = corpus.search(q, k=6, video_ids=[VID_A, VID_B, VID_C], balanced=True)
    assert {h.video_id for h in balanced} == {VID_A, VID_B, VID_C}
    order = [h.video_id for h in balanced][:3]
    assert sorted(order) == sorted([VID_A, VID_B, VID_C])          # interleaved, not grouped
    single = corpus.search(q, k=3, video_ids=[VID_A], balanced=True)
    assert all(h.video_id == VID_A for h in single)                  # one video: unchanged path


def test_comparison_wording_is_detected():
    from escalation import is_multi_video_question
    assert is_multi_video_question("Do Demis and Mark give similar advice?")
    assert is_multi_video_question("Is this the same as what the other video says?")
    assert not is_multi_video_question("What prices did Zuckerberg give for the Quest 3S?")
