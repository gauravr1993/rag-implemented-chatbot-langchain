import io
import json
from unittest.mock import Mock

from eval_scripts.test_rag import evaluate


def test_generation_grades_and_partial_failure():
    judge = Mock(model_name="test-judge")
    grade = dict(claims=[dict(claim="It cooled.", source_id="2", quote="cooling trend"),
                         dict(claim="It snowed.", source_id=2, quote="snow")],
                 relevance=2, correctness=1, relevance_reason="On topic", correctness_reason="Extra claim")
    judge.invoke.side_effect = [Mock(content='{"claims": ['), Mock(content=json.dumps(grade)),
                                Mock(content=json.dumps(dict(grade, claims=[]))),
                                Mock(content="invalid"), Mock(content="invalid")]
    report = io.StringIO()
    result = dict(answer="Cooling trend【Source\u202f2】", sources=[
        dict(source_id=1, content="irrelevant"),
        dict(source_id=2, district="Dhanbad", source="Dhanbad.txt", section="Summary",
             content="District report\n" * 20 + "A cooling trend")])
    cases = [("example", dict(query="Trend?", ground_truth="cooling"))] * 3
    assert evaluate(lambda q: result, cases, report, k=1, scorer=lambda ref, docs: [0],
                    judge=judge) == 1
    first, abstention, failure, summary = map(json.loads, report.getvalue().splitlines())
    assert first["sources"] == failure["sources"] == result["sources"]
    assert first["citations_valid"] is True
    assert first["generation"]["faithfulness"] == 0.5
    assert abstention["generation"]["faithfulness"] is None
    assert "generation_error" in failure and "token_f1" in failure
    assert summary["faithfulness_count"] == 1 and summary["answer_relevance_count"] == 2
    assert summary["mean_answer_correctness"] == 0.5 and summary["judge_failures"] == 1


def test_provider_json_error_retries_with_larger_budget():
    import httpx
    from groq import BadRequestError
    from evals.generation import grade_answer

    response = httpx.Response(400, request=httpx.Request("POST", "https://example.test"))
    judge = Mock()
    judge.invoke.side_effect = [
        BadRequestError("Invalid JSON", response=response,
                        body={"error": {"code": "json_validate_failed"}}),
        Mock(content=json.dumps(dict(claims=[], relevance=1, correctness=0,
                                     relevance_reason="Partial", correctness_reason="Missing"))),
    ]
    assert grade_answer(judge, "Question", "Unknown", "Reference", [])["answer_relevance"] == 0.5
    assert [call.kwargs["max_tokens"] for call in judge.invoke.call_args_list] == [2048, 4096]


def test_quote_calibration():
    from evals.generation import quote_match, verify_grade

    assert quote_match("NDVI score −0.42", "**NDVI** score\u202f-0.42") == "verified"
    assert quote_match("a decrease ... suggesting cooling", "a decrease in these parameters, suggesting cooling") == "shortened"
    assert quote_match("is ... increasing rapidly", "is not increasing rapidly") == "review"
    assert quote_match("0.42", "-0.42") == "unverified"
    assert quote_match("0.42", "0.421") == "unverified"
    assert verify_grade({"claims": [], "abstained": True}, [])["faithfulness"] is None


def test_missing_context_and_mixed_answers():
    from evals.generation import verify_grade

    grade = dict(abstained=False, claims=[dict(source_id=None, quote="", claim="No evidence")])
    refusal = "The available documents do not contain any information about rainfall."
    result = verify_grade(grade, [], refusal)
    assert result["abstained"] and not result["judge_abstained"]
    assert result["faithfulness"] is None
    assert verify_grade(result, [], refusal) == result
    mixed = verify_grade(grade, [], refusal + " Rainfall rose.")
    assert mixed["abstention_review"] and mixed["faithfulness"] == 0


def test_quote_boundaries_and_metadata():
    from evals.generation import quote_match

    header = "District: Gumla\nSection: Summary\n"
    passage = header + "Temperature fell.\nLAI declined -0.5653, affecting growth."
    assert quote_match(header + "LAI declined -0.5653.", passage) == "verified"
    assert quote_match("LAI declined -0.56.", passage) == "unverified"
    assert quote_match("5653.", passage) == "unverified"
    assert quote_match("0.5653.", passage) == "unverified"
    assert quote_match("LAI declined.", "LAI declined only slightly") == "unverified"
    assert quote_match(header.replace("Gumla", "Chatra") + "LAI declined -0.5653.", passage) == "unverified"
