"""Run with python -m eval_scripts.test_rag [--limit N] [dataset.json ...]."""
import argparse
import json
import re
import sys
from datetime import datetime, timezone
from tempfile import NamedTemporaryFile
from collections import Counter
from pathlib import Path
from statistics import mean

from evals.generation import grade_answer, verify_grade
from src.pipeline import run_pipeline


def load_cases(paths):
    for path in paths:
        rows = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(rows, list) or not rows:
            raise ValueError(f"{path}: expected a nonempty array")
        for index, row in enumerate(rows, 1):
            if not isinstance(row, dict) or any(
                not isinstance(row.get(key), str) or not row[key].strip()
                for key in ("query", "ground_truth")
            ):
                raise ValueError(f"{path}, row {index}: expected query and ground_truth text")
            yield path.name, row


def token_f1(answer, reference):
    def tokens(text):
        return Counter(re.findall(r"\w+", text.casefold()))

    actual, expected = tokens(answer), tokens(reference)
    overlap = sum((actual & expected).values())
    return 2 * overlap / (sum(actual.values()) + sum(expected.values())) if overlap else 0.0


def write_result(record, report):
    line = json.dumps(record, ensure_ascii=False)
    if report is not None:
        print(line, file=report, flush=True)
    print(line)


def semantic_scorer():
    from sentence_transformers import SentenceTransformer

    model = SentenceTransformer("all-mpnet-base-v2")

    def score(reference, passages):
        vectors = model.encode([reference, *passages], normalize_embeddings=True)
        return (vectors[1:] @ vectors[0]).tolist()

    return score


def daily_quota_error(exc):
    return getattr(exc, "status_code", None) == 429 and "tokens per day" in str(exc).lower()


def resume_records(path):
    with path.open(encoding="utf-8") as stream:
        records = [json.loads(line) for line in stream if line.strip()]
    return {(r["dataset"], r["query"], r["ground_truth"]): r for r in records if "answer" in r}


def evaluate(ask, cases, report=None, *, k=5, scorer=None, judge=None, previous=None):
    if not 1 <= k <= 5:
        raise ValueError("k must be between 1 and the pipeline cutoff of 5")
    if scorer is None:
        scorer = semantic_scorer()
    precision_scores = []
    reference_hits = []
    reciprocal_ranks = []
    scores = []
    valid_count = 0
    failures = 0
    judge_failures = 0
    abstentions = reported = 0
    generation_scores = {name: [] for name in ("faithfulness", "answer_relevance", "answer_correctness")}
    pending = []
    records = previous or {}
    for dataset, row in cases:
        cached = records.get((dataset, row["query"], row["ground_truth"]))
        if cached and cached.get("k") == k and (judge is None or "generation" in cached):
            if judge is not None and "sources" in cached:
                cached = dict(cached, generation=verify_grade(
                    cached["generation"], cached["sources"], cached["answer"]))
            write_result(cached, report)
            scores.append(cached["token_f1"])
            precision_scores.append(cached["precision_at_k"])
            reciprocal_ranks.append(cached["reciprocal_rank_at_k"])
            reference_hits.append(cached["reference_recall_at_k"])
            valid_count += cached["citations_valid"]
            if judge is not None:
                reported += cached["generation"].get("judge_abstained", cached["generation"].get("abstained", False))
                abstentions += bool(cached["generation"].get("abstained"))
                for metric, values in generation_scores.items():
                    value = cached["generation"][metric]
                    if value is not None:
                        values.append(value)
        else:
            pending.append((dataset, row))
    reused = len(scores)
    stopped = False
    for dataset, row in pending:
        result = None
        try:
            result = ask(row["query"])
            answer = result["answer"]
            if not answer.strip():
                raise ValueError("empty answer")
            source_ids = {source["source_id"] for source in result["sources"]}
            citations = {int(left or right) for left, right in re.findall(r"(?:\[Source\s+(\d+)\]|【Source\s+(\d+)】)", answer)}
            valid = bool(citations) and citations <= source_ids
            score = token_f1(answer, row["ground_truth"])
            passages = [source["content"] for source in result["sources"][:k]]
            similarities = scorer(row["ground_truth"], passages) if passages else []
            ranks = [i for i, similarity in enumerate(similarities, 1) if similarity >= 0.7]
            precision = len(ranks) / k
            # Each dataset row has one reference answer. Its coverage is a binary hit.
            recall = int(bool(ranks))
            reciprocal_rank = 1 / ranks[0] if ranks else 0.0
            precision_scores.append(precision)
            reference_hits.append(recall)
            reciprocal_ranks.append(reciprocal_rank)
            scores.append(score)
            valid_count += valid
            record = dict(dataset=dataset, **row, answer=answer, sources=result["sources"], token_f1=score,
                          citations_valid=valid, k=k, precision_at_k=precision,
                          reference_recall_at_k=recall, reciprocal_rank_at_k=reciprocal_rank,
                          passage_similarities=similarities)
        except Exception as exc:
            stopped = daily_quota_error(exc)
            failures += 1
            record = dict(dataset=dataset, query=row["query"], error=str(exc))
            if result is not None and "sources" in result:
                record["sources"] = result["sources"]
        else:
            if judge is not None:
                try:
                    grades = grade_answer(judge, row["query"], answer, row["ground_truth"], result["sources"])
                    record["generation"] = grades
                    reported += grades["judge_abstained"]
                    abstentions += grades["abstained"]
                    for metric, values in generation_scores.items():
                        if grades[metric] is not None:
                            values.append(grades[metric])
                except Exception as exc:
                    stopped = daily_quota_error(exc)
                    judge_failures += 1
                    record["generation_error"] = str(exc)
        write_result(record, report)
        if stopped:
            break
    generation_summary = {}
    if judge is not None:
        generation_summary = dict(judge_model=judge.model_name, judge_failures=judge_failures,
                                  judge_reported_abstentions=reported, abstentions=abstentions)
        for metric, values in generation_scores.items():
            generation_summary[f"mean_{metric}"] = mean(values) if values else None
            generation_summary[f"{metric}_count"] = len(values)
    write_result(dict(**generation_summary, k=k, relevance_model="all-mpnet-base-v2", similarity_threshold=0.7,
                      mean_precision_at_k=mean(precision_scores) if scores else None,
                      mean_reference_recall_at_k=mean(reference_hits) if scores else None,
                      mrr_at_k=mean(reciprocal_ranks) if scores else None,
                      completed=len(scores), failed=failures, reused=reused, stopped_on_quota=stopped,
                      unattempted=len(pending) + reused - len(scores) - failures,
                      mean_token_f1=mean(scores) if scores else None,
                      valid_citation_rate=valid_count / len(scores) if scores else None), report)
    return failures + judge_failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="*")
    parser.add_argument("--limit", type=int, help="Maximum total queries to evaluate")
    parser.add_argument("--k", type=int, choices=range(1, 6), default=5,
                        help="Evaluate the first K reranked passages (default 5)")
    parser.add_argument("--judge", action="store_true",
                        help="Grade faithfulness, relevance, and correctness with one extra Groq call per answer")
    parser.add_argument("--resume", type=Path, help="Reuse completed cases from a compatible JSONL report")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    paths = args.datasets or sorted(Path(__file__).with_name("retrievers").glob("*.json"))
    cases = list(load_cases(paths))[:args.limit]
    if not cases:
        parser.error("No evaluation cases found")
    previous = resume_records(args.resume) if args.resume else None
    ask = run_pipeline()
    judge = None
    if args.judge:
        from src.qa_chain import get_llm
        judge = get_llm()
    directory = Path(__file__).resolve().with_name("results")
    directory.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                            prefix=f"rag_{timestamp}_", suffix=".jsonl", delete=False) as report:
        print(f"Evaluation report: {report.name}", file=sys.stderr)
        status = int(bool(evaluate(ask, cases, report, k=args.k, judge=judge, previous=previous)))

    from src.evaluation_audit import publish
    publish(report.name)
    return status


if __name__ == "__main__":
    raise SystemExit(main())
