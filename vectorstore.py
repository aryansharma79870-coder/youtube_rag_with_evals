"""Step 3 - vector store.

Idempotent and self-healing:
  - chunk ids are content-addressed (they include a hash of the text), so a re-chunk produces
    new ids instead of silently mixing old and new chunks;
  - if the collection on disk contains a different id set (old chunking, old embedding model,
    interrupted run), the collection is rebuilt once;
  - collection names include the retrieval configuration + embedding model so a 384-d MiniLM
    collection can never be queried with a 512-d test embedding.
"""
from __future__ import annotations

import hashlib
import re
import threading


def _embedding_key(embedding) -> str:
    name = getattr(embedding, "model_name", None) or type(embedding).__name__
    return re.sub(r"[^A-Za-z0-9]+", "_", str(name)).strip("_")[:48]


def collection_name_for(video_id: str, strategy: str, chunk_size: int, chunk_overlap: int,
                        embedding, parent_size: int | None = None) -> str:
    key = _embedding_key(embedding)
    parent = f"_p{parent_size}" if parent_size else ""
    return f"yt_{video_id}_{strategy}_{chunk_size}_{chunk_overlap}{parent}_{key}"


_CHROMA_LOCK = threading.RLock()


def create_vectorstore(chunks, collection_name="youtube_rag", persist_directory="./chroma_db",
                       embedding=None, rebuild=False):
    """Open (and if needed rebuild) one collection. Serialised process-wide.

    Chroma's client set-up is not safe when several threads create clients for the same persist
    directory at once (seen as "Could not connect to tenant default_tenant", a KeyError on the
    path, or "'RustBindingsAPI' object has no attribute 'bindings'"). Index building happens once
    per video, so a global lock here costs nothing noticeable; queries afterwards stay concurrent.
    """
    with _CHROMA_LOCK:
        return _create_vectorstore(chunks, collection_name, persist_directory, embedding, rebuild)


def _create_vectorstore(chunks, collection_name, persist_directory, embedding, rebuild):
    from langchain_chroma import Chroma

    if embedding is None:
        from embeddings import embeddings as embedding  # lazy: HF model loads only if needed

    def open_store():
        return Chroma(collection_name=collection_name, embedding_function=embedding,
                      persist_directory=persist_directory)

    vs = open_store()
    new_ids = [c.metadata["chunk_id"] for c in chunks]

    try:
        existing = set(vs.get(include=[]).get("ids", []))
    except Exception:  # noqa: BLE001 - empty/corrupt collection -> rebuild
        existing = set()

    # Exact set equality is the safest signal: no stale chunks, no duplicate chunks, no
    # silently-skipped re-embeds when the count happens to match.
    if rebuild or existing != set(new_ids):
        try:
            vs.delete_collection()
        except Exception:  # noqa: BLE001
            pass
        vs = open_store()
        if new_ids:
            vs.add_documents(chunks, ids=new_ids)

    # A tiny fingerprint helps a human debug which index is on disk.
    try:
        fingerprint = hashlib.sha1("|".join(new_ids).encode("utf-8")).hexdigest()[:12]
        vs._collection.modify(metadata={"index_fingerprint": fingerprint, "n_chunks": len(new_ids)})
    except Exception:  # noqa: BLE001 - metadata is a nice-to-have, not required
        pass
    return vs
