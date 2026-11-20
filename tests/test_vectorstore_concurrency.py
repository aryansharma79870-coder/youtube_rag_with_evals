"""Opening/building Chroma indexes from several threads at once must not crash.

Found in the browser: the login warm-up thread rebuilt existing videos while "Add video" built a
new one, and Chroma raised ``'RustBindingsAPI' object has no attribute 'bindings'`` / ``KeyError``
on the persist path when two threads created clients for the same directory concurrently.
"""
import threading

from langchain_core.documents import Document

from tests.fakes import HashEmbeddings
from vectorstore import create_vectorstore


def _chunks(tag, n=20):
    return [Document(page_content=f"{tag} sentence number {i} about topic {tag}",
                     metadata={"chunk_id": f"{tag}-{i:03d}"}) for i in range(n)]


def test_parallel_index_builds_in_one_directory(tmp_path):
    persist = str(tmp_path / "chroma")
    errors, stores = [], {}
    barrier = threading.Barrier(6)

    def build(i):
        try:
            barrier.wait(5)                       # maximise overlap: all threads start together
            stores[i] = create_vectorstore(_chunks(f"v{i}"), collection_name=f"coll_{i}",
                                           persist_directory=persist, embedding=HashEmbeddings())
        except Exception as exc:  # noqa: BLE001
            errors.append(f"{type(exc).__name__}: {exc}")

    threads = [threading.Thread(target=build, args=(i,)) for i in range(6)]
    [t.start() for t in threads]
    [t.join(60) for t in threads]
    assert not errors, errors
    for i, vs in stores.items():
        hits = vs.similarity_search(f"v{i} topic", k=1)
        assert hits and hits[0].metadata["chunk_id"].startswith(f"v{i}-")
