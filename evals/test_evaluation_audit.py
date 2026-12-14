import json
from unittest.mock import Mock

from src.evaluation_audit import publish


def test_partial_upload_replays_with_stable_ids(tmp_path):
    path = tmp_path / "rag_sample.jsonl"
    records = [dict(query="Trend?", dataset="test", generation={"faithfulness": None}),
               dict(completed=1, k=5, mean_faithfulness=None)]
    path.write_text("\n".join(map(json.dumps, records)))
    client = Mock()
    execute = client.table.return_value.upsert.return_value.execute
    execute.side_effect = [None, OSError("offline")]
    assert not publish(path, client)
    assert list(tmp_path.glob("*.audit-pending"))
    first = client.table.return_value.upsert.call_args_list.copy()
    execute.side_effect = None
    assert publish(path, client)
    assert client.table.return_value.upsert.call_args_list[2:] == first
    assert not list(tmp_path.glob("*.audit-pending"))
    assert first[1].args[0][0]["metrics"] == {"faithfulness": None}
