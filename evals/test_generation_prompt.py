from langchain_core.documents import Document
from langchain_core.runnables import RunnableLambda

from evals.generation import refusal_kind
from src.generate_answer import NO_EVIDENCE, generate_answer, prompt


def test_prompt_keeps_evidence_and_citation_numbers_aligned():
    docs = [
        Document(page_content="Rainfall increased.", metadata={"district": "Chatra"}),
        Document(page_content="LAI declined (-0.5653).", metadata={"district": "Gumla"}),
    ]
    query = "What does LAI show in Gumla?"
    answer = "Gumla's LAI declined (-0.5653) [Source 2]."

    def inspect_messages(value):
        system, human = value.to_messages()
        assert system.type == "system" and NO_EVIDENCE in system.content
        assert query in human.content and query not in system.content
        for i, doc in enumerate(docs, 1):
            block = human.content.split("[Source ")[i]
            assert block.startswith(f"{i}]")
            assert f"District: {doc.metadata['district']}" in block
            assert doc.page_content in block
        return answer

    result = generate_answer(query, docs, prompt | RunnableLambda(inspect_messages))
    assert result["answer"] == answer
    assert result["sources"][1]["source_id"] == 2
    assert result["sources"][1]["content"] == docs[1].page_content


def test_missing_evidence_matches_evaluator_without_model_call():
    result = generate_answer("What is the trend?", [], None)
    assert result["answer"] == NO_EVIDENCE
    assert refusal_kind(NO_EVIDENCE) == "pure"
    assert result["sources"] == []
