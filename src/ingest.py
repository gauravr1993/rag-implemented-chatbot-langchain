"""Incrementally synchronize the configured reports directory with local Qdrant."""
import hashlib
import os
import uuid
from contextlib import closing
from pathlib import Path

from langchain_core.documents import Document
from qdrant_client import models

from src.config import DATA_PATH
from src.ingestion_audit import AuditRun, flush
from src.manifest import document_id, open_manifest
from src.process_docs import create_chunks, preprocess_documents, split_into_sections
from src.vector_store import COLLECTION, ROOT, Store


def raise_scan_error(error):
    raise error


def ingest(store, directory, manifest_path):
    with closing(open_manifest(manifest_path)) as db:
        audit = AuditRun(db)
        with db:
            audit.snapshot("running")
        try:
            synchronize(store, directory, db, audit)
        except Exception as exc:
            error = f"{type(exc).__name__}: {str(exc)[:500]}"
            with db:
                if audit.document:
                    audit.event("failed", error)
                audit.snapshot("failed", error)
            raise
        else:
            with db:
                audit.snapshot("completed")
        finally:
            flush(db)
    print(" | ".join(f"{key}: {count}" for key, count in audit.counts.items()))
    return audit.counts


def synchronize(store, directory, db, audit):
    counts = audit.counts
    directory = Path(directory)
    if not directory.is_dir():
        raise FileNotFoundError(directory)
    files = {}
    for folder, _, names in os.walk(directory, onerror=raise_scan_error):
        for name in sorted(names):
            if name.endswith(".txt"):
                path = Path(folder, name)
                relative = path.relative_to(directory).as_posix()
                files[document_id(relative)] = (path, relative)

    if not store.client.collection_exists(COLLECTION):
        # Invalidate old manifest entries before rebuilding a missing collection.
        with db:
            db.execute("DELETE FROM documents")
            db.execute("DELETE FROM pending")
        store.client.create_collection(COLLECTION, vectors_config=models.VectorParams(
            size=store.encoder.get_sentence_embedding_dimension(), distance=models.Distance.COSINE
        ))
    known = dict(db.execute("SELECT doc_id, content_hash FROM documents"))
    pending = {row[0] for row in db.execute("SELECT doc_id FROM pending")}
    for doc_id, (path, relative) in files.items():
        audit.document = (doc_id, relative)
        raw = path.read_bytes()
        digest = hashlib.sha256(raw).hexdigest()
        if known.get(doc_id) == digest and doc_id not in pending:
            counts["Skipped"] += 1
            continue
        doc = Document(page_content=raw.decode("utf-8"), metadata={"source": relative})
        chunks = create_chunks(split_into_sections(preprocess_documents([doc])))
        # Journal before changing Qdrant so retries also clean partially written new files.
        with db:
            db.execute("INSERT OR IGNORE INTO pending VALUES (?)", (doc_id,))
        if doc_id in known or doc_id in pending:
            store.remove(doc_id)
        for start in range(0, len(chunks), 64):
            batch = chunks[start:start + 64]
            vectors = store.encoder.encode([chunk.page_content for chunk in batch])
            points = []
            for index, (chunk, vector) in enumerate(zip(batch, vectors), start):
                points.append(models.PointStruct(
                    id=str(uuid.uuid5(uuid.UUID(doc_id), str(index))), vector=vector.tolist(),
                    payload=dict(chunk.metadata, doc_id=doc_id, file_path=relative,
                                 chunk_index=index, text=chunk.page_content)
                ))
            store.client.upsert(COLLECTION, points, wait=True)
        with db:
            db.execute("""INSERT OR REPLACE INTO documents
                (doc_id, file_path, content_hash, updated_at) VALUES (?, ?, ?, CURRENT_TIMESTAMP)""",
                       (doc_id, relative, digest))
            db.execute("DELETE FROM pending WHERE doc_id=?", (doc_id,))
            audit.event("updated" if doc_id in known else "added")
        counts["Updated" if doc_id in known else "Added"] += 1
    for doc_id in (known.keys() | pending) - files.keys():
        row = db.execute("SELECT file_path FROM documents WHERE doc_id=?", (doc_id,)).fetchone()
        audit.document = (doc_id, row[0] if row else None)
        with db:
            db.execute("INSERT OR IGNORE INTO pending VALUES (?)", (doc_id,))
        store.remove(doc_id)
        with db:
            db.execute("DELETE FROM documents WHERE doc_id=?", (doc_id,))
            db.execute("DELETE FROM pending WHERE doc_id=?", (doc_id,))
            audit.event("deleted")
        counts["Deleted"] += 1


if __name__ == "__main__":
    store = Store(ROOT / "qdrant_data")
    try:
        ingest(store, ROOT / DATA_PATH, ROOT / "manifest.db")
    finally:
        store.close()
