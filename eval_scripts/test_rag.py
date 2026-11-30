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


def evaluate(ask, cases, report=None, *, k=5, scorer=None):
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
    for dataset, row in cases:
        try:
            result = ask(row["query"])
            answer = result["answer"]
            if not answer.strip():
                raise ValueError("empty answer")
            source_ids = {source["source_id"] for source in result["sources"]}
            citations = {int(i) for i in re.findall(r"\[Source (\d+)\]", answer)}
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
            record = dict(dataset=dataset, **row, answer=answer, token_f1=score,
                          citations_valid=valid, k=k, precision_at_k=precision,
                          reference_recall_at_k=recall, reciprocal_rank_at_k=reciprocal_rank,
                          passage_similarities=similarities)
        except Exception as exc:
            failures += 1
            record = dict(dataset=dataset, query=row["query"], error=str(exc))
        write_result(record, report)
    write_result(dict(k=k, relevance_model="all-mpnet-base-v2", similarity_threshold=0.7,
                      mean_precision_at_k=mean(precision_scores) if scores else None,
                      mean_reference_recall_at_k=mean(reference_hits) if scores else None,
                      mrr_at_k=mean(reciprocal_ranks) if scores else None,
                      completed=len(scores), failed=failures,
                      mean_token_f1=mean(scores) if scores else None,
                      valid_citation_rate=valid_count / len(scores) if scores else None), report)
    return failures


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("datasets", type=Path, nargs="*")
    parser.add_argument("--limit", type=int, help="Maximum total queries to evaluate")
    parser.add_argument("--k", type=int, choices=range(1, 6), default=5,
                        help="Evaluate the first K reranked passages (default 5)")
    args = parser.parse_args()
    if args.limit is not None and args.limit < 1:
        parser.error("--limit must be positive")
    paths = args.datasets or sorted(Path(__file__).with_name("retrievers").glob("*.json"))
    cases = list(load_cases(paths))[:args.limit]
    if not cases:
        parser.error("No evaluation cases found")
    ask = run_pipeline()
    directory = Path(__file__).resolve().with_name("results")
    directory.mkdir(exist_ok=True)
    timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S.%fZ")
    with NamedTemporaryFile(mode="w", encoding="utf-8", dir=directory,
                            prefix=f"rag_{timestamp}_", suffix=".jsonl", delete=False) as report:
        print(f"Evaluation report: {report.name}", file=sys.stderr)
        return int(bool(evaluate(ask, cases, report, k=args.k)))


if __name__ == "__main__":
    raise SystemExit(main())
