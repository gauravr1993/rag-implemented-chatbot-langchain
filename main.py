from argparse import ArgumentParser

from src.pipeline import run_pipeline


def parse_query(argv=None) -> str:
    parser = ArgumentParser(description="Ask a question about the Jharkhand reports.")
    parser.add_argument(
        "query",
        nargs="?",
        default="What does a negative DPPD score for Leaf Area Index (LAI) indicate for Jharkhand districts?",
    )
    query = parser.parse_args(argv).query.strip()
    if not query:
        parser.error("query must contain text")
    return query


def main(argv=None) -> None:
    query = parse_query(argv)
    rag_pipeline = run_pipeline()
    response = rag_pipeline(query)
    print(response["answer"])


if __name__ == "__main__":
    main()
