"""Recheck saved evidence offline with python -m eval_scripts.rescore_generation REPORT.jsonl."""
import argparse
import json
from datetime import datetime, timezone
from pathlib import Path
from statistics import mean

from evals.generation import verify_grade


def rescore(path):
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    if not rows or "completed" not in rows[-1]:
        raise ValueError("Expected a JSONL evaluation report with a final summary")
    summary = rows.pop()
    scores = []
    graded = [row for row in rows if "generation" in row]
    if not graded or any("sources" not in row for row in graded):
        raise ValueError("Offline rescoring requires graded answers with saved sources")
    for row in graded:
        grade = row["generation"]
        row["previous_faithfulness"] = grade["faithfulness"]
        row["generation"] = verify_grade(grade, row["sources"], row["answer"])
        score = row["generation"]["faithfulness"]
        if score is not None:
            scores.append(score)
    summary.update(abstentions=sum(row["generation"]["abstained"] for row in graded),
                   judge_reported_abstentions=sum(row["generation"]["judge_abstained"] for row in graded),
                   rescored_from=path.name, faithfulness_count=len(scores),
                   mean_faithfulness=mean(scores) if scores else None)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    output = path.with_name(f"rescored_{timestamp}.jsonl")
    with output.open("x", encoding="utf-8") as stream:
        for record in [*rows, summary]:
            print(json.dumps(record, ensure_ascii=False), file=stream)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    print(rescore(parser.parse_args().report))
