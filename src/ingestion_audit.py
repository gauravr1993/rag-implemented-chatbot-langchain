"""Durable FIFO delivery of ingestion metadata to Supabase."""
import json
import logging
import uuid
from datetime import datetime, timezone


def now():
    return datetime.now(timezone.utc).isoformat()


def enqueue(db, table, record):
    db.execute("INSERT INTO audit_outbox (target, payload) VALUES (?, ?)",
               (table, json.dumps(record)))


class AuditRun:
    def __init__(self, db):
        self.db = db
        self.id = str(uuid.uuid4())
        self.started = now()
        self.document = None
        self.counts = dict(Added=0, Updated=0, Deleted=0, Skipped=0)

    def snapshot(self, status, error=None):
        record = {key.lower(): value for key, value in self.counts.items()}
        enqueue(self.db, "ingestion_runs", dict(
            record, id=self.id, started_at=self.started, status=status, error=error,
            finished_at=None if status == "running" else now()
        ))

    def event(self, action, error=None):
        doc_id, path = self.document
        enqueue(self.db, "ingestion_events", dict(
            id=str(uuid.uuid4()), run_id=self.id, doc_id=doc_id, file_path=path,
            occurred_at=now(), action=action, error=error
        ))


def flush(db, client=None):
    """Delete an outbox row only after its stable ID is acknowledged."""
    try:
        if client is None:
            from utils.supabase_client import MissingSupabaseConfig, get_client
            try:
                client = get_client(audit=True)
            except MissingSupabaseConfig as exc:
                logging.getLogger(__name__).warning("Supabase audit queued locally. %s", exc)
                return
        while row := db.execute(
            "SELECT seq, target, payload FROM audit_outbox ORDER BY seq LIMIT 1"
        ).fetchone():
            seq, table, payload = row
            client.table(table).upsert(json.loads(payload), on_conflict="id").execute()
            with db:
                db.execute("DELETE FROM audit_outbox WHERE seq=?", (seq,))
    except Exception as exc:
        logging.getLogger(__name__).warning(
            "Supabase ingestion audit pending (%s). Will retry on the next run.",
            type(exc).__name__
        )
