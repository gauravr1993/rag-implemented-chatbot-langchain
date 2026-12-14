import json
from pathlib import Path
from argparse import ArgumentParser

from src.pipeline import run_pipeline


def parse_args(argv=None):
    parser = ArgumentParser(description="Ask a question about the Jharkhand reports.")
    parser.add_argument(
        "query",
        nargs="?",
        default="What does a negative DPPD score for Leaf Area Index (LAI) indicate for Jharkhand districts?",
    )
    parser.add_argument("--trace", type=Path, metavar="FILE", help="Write the query trace as JSON")
    args = parser.parse_args(argv)
    query = args.query.strip()
    if not query:
        parser.error("query must contain text")
    args.query = query
    return args


def parse_query(argv=None) -> str:
    return parse_args(argv).query


def main(argv=None) -> None:
    args = parse_args(argv)
    rag_pipeline = run_pipeline()
    response = rag_pipeline(args.query, trace=True) if args.trace else rag_pipeline(args.query)
    if args.trace:
        args.trace.parent.mkdir(parents=True, exist_ok=True)
        args.trace.write_text(json.dumps(response["trace"], indent=2, ensure_ascii=False), encoding="utf-8")
    print(response["answer"])


if __name__ == "__main__":
    main()