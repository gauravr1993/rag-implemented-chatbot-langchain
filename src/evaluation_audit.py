"""Publish saved evaluation reports. Retry with python -m src.evaluation_audit REPORT ..."""
import argparse
import json
import logging
import uuid
from datetime import datetime, timezone
from pathlib import Path


def _upload(path, client=None):
    path = Path(path)
    run_id = str(uuid.uuid5(uuid.NAMESPACE_URL, "agribot/evaluations/" + path.name))
    if path.suffix == ".jsonl":
        with path.open(encoding="utf-8") as stream:
            records = [json.loads(line) for line in stream if line.strip()]
        metrics = records.pop()
        if "completed" not in metrics:
            raise ValueError("Evaluation report has no final summary")
        kind = "generation"
        config = {"datasets": sorted({row["dataset"] for row in records}), "k": metrics["k"]}
    else:
        report = json.loads(path.read_text(encoding="utf-8"))
        kind = "retrieval"
        metrics = {"modes": report["summary"]}
        records = report["queries"]
        config = {k: report[k] for k in ("dataset", "dense_mode", "k") if k in report}
    events = []
    for index, row in enumerate(records, 1):
        if kind == "generation":
            scores = {k: row[k] for k in ("precision_at_k", "reference_recall_at_k",
                      "reciprocal_rank_at_k", "citations_valid", "token_f1") if k in row}
            scores.update({k: v for k, v in row.get("generation", {}).items() if k in
                           ("faithfulness", "answer_correctness", "answer_relevance", "abstained")})
        else:
            scores = {mode: {k: v for k, v in values.items() if k not in
                      ("ranked", "matched_evidence_ids")} for mode, values in row["modes"].items()}
        events.append(dict(id=str(uuid.uuid5(uuid.UUID(run_id), str(index))), run_id=run_id,
                           case_index=index, query=row["query"], dataset=row.get("dataset", config.get("dataset")),
                           status="failed" if "error" in row else "judge_failed" if "generation_error" in row else "completed",
                           metrics=scores))
    run = dict(id=run_id, kind=kind, report=path.name, config=config, metrics=metrics,
               recorded_at=datetime.fromtimestamp(path.stat().st_mtime, timezone.utc).isoformat())
    try:
        if client is None:
            from utils.supabase_client import get_client
            client = get_client(audit=True)
        client.table("evaluation_runs").upsert(run, on_conflict="id").execute()
        for offset in range(0, len(events), 100):
            client.table("evaluation_events").upsert(events[offset:offset+100], on_conflict="id").execute()
    except Exception as exc:
        logging.getLogger(__name__).warning("Evaluation audit pending (%s). Retry: python -m src.evaluation_audit %s",
                                            type(exc).__name__, path)
        return False
    return True


def publish(path, client=None):
    """Persist a retry marker before delivery. The local report is the payload."""
    path = Path(path)
    marker = path.with_name(path.name + ".audit-pending")
    marker.touch(exist_ok=True)
    delivered = _upload(path, client)
    if delivered:
        marker.unlink(missing_ok=True)
        for pending in sorted(path.parent.glob("*.audit-pending")):
            report = pending.with_suffix("")
            if report.exists() and _upload(report, client):
                pending.unlink(missing_ok=True)
    return delivered


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reports", nargs="+", type=Path)
    raise SystemExit(int(False in [publish(path) for path in parser.parse_args().reports]))
