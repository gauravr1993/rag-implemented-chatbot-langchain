from contextlib import closing

import numpy as np
import pytest
from unittest.mock import Mock

from src.ingestion_audit import flush

from src.ingest import ingest
from src.manifest import document_id, open_manifest
from src.vector_store import Store


@pytest.fixture(autouse=True)
def offline_audit(monkeypatch):
    monkeypatch.setattr("src.ingest.flush", lambda db: None)


class TestEncoderStub:
    def get_sentence_embedding_dimension(self):
        return 2

    def encode(self, texts):
        return np.ones((len(texts), 2))


def test_file_lifecycle(tmp_path):
    directory = tmp_path / "reports"
    directory.mkdir()
    report = directory / "district.txt"
    manifest = tmp_path / "manifest.db"
    store = Store(tmp_path / "vectors")
    store.encoder = TestEncoderStub()
    try:
        report.write_text("original report. " * 150)
        assert ingest(store, directory, manifest)["Added"] == 1
        assert len(list(store.documents())) > 1
        assert ingest(store, directory, manifest)["Skipped"] == 1
        report.write_text("replacement report")
        assert ingest(store, directory, manifest)["Updated"] == 1
        doc, = store.documents()
        assert doc.metadata["chunk_index"] == 0
        assert doc.metadata["doc_id"] == document_id("district.txt")
        assert "replacement report" in doc.page_content
        report.unlink()
        assert ingest(store, directory, manifest)["Deleted"] == 1
        assert list(store.documents()) == []
        with closing(open_manifest(manifest)) as db:
            assert db.execute("SELECT * FROM documents").fetchall() == []
            # A lost acknowledgement must retry the same remote primary key.
            client = Mock()
            execute = client.table.return_value.upsert.return_value.execute
            execute.side_effect = ConnectionError()
            flush(db, client)
            first = client.table.return_value.upsert.call_args
            execute.side_effect = None
            flush(db, client)
            calls = client.table.return_value.upsert.call_args_list
            assert calls[1] == first
            records = [call.args[0] for call in calls[1:]]
            assert [r["action"] for r in records if "action" in r] == ["added", "updated", "deleted"]
            assert sum(r.get("skipped", 0) for r in records) == 1
            assert db.execute("SELECT count(*) FROM audit_outbox").fetchone() == (0,)
    finally:
        store.close()


def test_interrupted_update_is_repaired_even_if_file_reverts(tmp_path, monkeypatch):
    import pytest

    directory = tmp_path / "reports"
    directory.mkdir()
    path = directory / "one.txt"
    path.write_text("original")
    manifest = tmp_path / "manifest.db"
    store = Store(tmp_path / "vectors")
    store.encoder = TestEncoderStub()
    try:
        ingest(store, directory, manifest)
        path.write_text("updated")

        def fail(*args, **kwargs):
            raise RuntimeError("interrupted write")

        with monkeypatch.context() as patch:
            patch.setattr(store.client, "upsert", fail)
            with pytest.raises(RuntimeError, match="interrupted write"):
                ingest(store, directory, manifest)
        path.write_text("original")
        assert ingest(store, directory, manifest)["Updated"] == 1
        doc, = store.documents()
        assert "original" in doc.page_content
    finally:
        store.close()
