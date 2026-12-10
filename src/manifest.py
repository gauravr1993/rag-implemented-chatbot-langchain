import sqlite3
import uuid


def document_id(relative_path):
    return str(uuid.uuid5(uuid.NAMESPACE_DNS, relative_path))


def open_manifest(path):
    db = sqlite3.connect(path)
    db.executescript("""
        CREATE TABLE IF NOT EXISTS documents (
            doc_id TEXT PRIMARY KEY, file_path TEXT NOT NULL,
            content_hash TEXT NOT NULL, updated_at TIMESTAMP NOT NULL DEFAULT CURRENT_TIMESTAMP
        );
        CREATE TABLE IF NOT EXISTS audit_outbox (
            seq INTEGER PRIMARY KEY AUTOINCREMENT, target TEXT NOT NULL, payload TEXT NOT NULL
        );
        CREATE TABLE IF NOT EXISTS pending (doc_id TEXT PRIMARY KEY);
    """)
    return db
