from src.pipeline import run_pipeline

if __name__ == "__main__":
    rag_pipeline = run_pipeline()
    while True:
        query = input("Ask a question (or 'exit'): ")
        if query.lower() == "exit":
            break
        response = rag_pipeline(query)
        answer = response['answer']
        sources = response['sources']
        print("\nNumber of Source Documents:")
        print(len(sources))
        print("Answer:", answer)
