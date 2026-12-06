from __future__ import annotations

from app.evals.runner import EvalReport, run_evals
from app.evals.test_cases import EvalCase


def _hit(filename: str, snippet: str = "") -> dict:
    return {
        "citation_id": "c1",
        "chunk_id": "chunk-1",
        "document_id": "doc-1",
        "filename": filename,
        "snippet": snippet,
    }


def _answer(answer: str, citations: list[dict], grounded: bool) -> dict:
    return {"answer": answer, "citations": citations, "grounded": grounded}


class FakePipeline:
    def __init__(self, responses: dict[str, dict]):
        self.responses = responses

    def __call__(self, question: str) -> dict:
        return self.responses[question]


def _in_corpus(prefix: str, n: int) -> list[EvalCase]:
    return [EvalCase(f"{prefix} q{i}", "refund") for i in range(n)]


def test_perfect_report_passes():
    cases = _in_corpus("in", 5) + [EvalCase("out q0", None), EvalCase("out q1", None)]
    responses = {
        **{
            case.question: _answer(
                "Refunds take 30 days [c1].", [_hit("policy.pdf", "refunds take 30 days")], True
            )
            for case in cases
            if case.expected_source_contains
        },
        "out q0": _answer("That is not in the knowledge base.", [], False),
        "out q1": _answer("That is not in the knowledge base.", [], False),
    }
    report = run_evals(cases, FakePipeline(responses))
    assert report.recall_at_5 == 1.0
    assert report.faithfulness == 1.0
    assert report.citation_validity == 1.0
    assert report.refusal_correctness == 1.0
    assert report.passed is True


def test_recall_counts_only_top_five_and_expected_source():
    cases = [EvalCase(f"in q{i}", "refund-policy") for i in range(5)]
    responses = {}
    for i, case in enumerate(cases):
        source = "other.pdf" if i == 0 else "refund-policy.pdf"
        snippet = "" if i == 0 else "refunds"
        responses[case.question] = _answer(
            "Refunds take 30 days [c1].", [_hit(source, snippet)], True
        )
    responses["out q0"] = _answer("That is not in the knowledge base.", [], False)
    cases.append(EvalCase("out q0", None))
    report = run_evals(cases, FakePipeline(responses))
    assert report.recall_at_5 == 0.8
    assert report.passed is True


def test_low_faithfulness_fails_the_gate():
    cases = _in_corpus("in", 5)
    responses = {}
    for i, case in enumerate(cases):
        grounded = i < 3
        responses[case.question] = _answer(
            "Refunds take 30 days [c1]." if grounded else "",
            [_hit("refund.pdf", "refunds")] if grounded else [],
            grounded,
        )
    report = run_evals(cases, FakePipeline(responses))
    assert report.faithfulness == 0.6
    assert report.passed is False


def test_invalid_citation_shape_is_rejected():
    cases = _in_corpus("in", 2)
    bad = {"citation_id": "c1", "chunk_id": "", "document_id": "d", "filename": "f", "snippet": ""}
    responses = {c.question: _answer("Refunds [c1].", [bad], True) for c in cases}
    report = run_evals(cases, FakePipeline(responses))
    assert report.citation_validity == 0.0
    assert report.passed is False


def test_out_of_corpus_must_be_refused():
    cases = [
        EvalCase("out q0", None),
        EvalCase("out q1", None),
    ]
    responses = {
        "out q0": _answer("It is 30 days.", [_hit("refund.pdf")], True),
        "out q1": _answer("That is not in the knowledge base.", [], False),
    }
    report = run_evals(cases, FakePipeline(responses))
    assert report.refusal_correctness == 0.5
    assert report.passed is False


def test_pipeline_exception_is_a_failed_case():
    class Boom:
        def __call__(self, question: str) -> dict:
            raise RuntimeError("upstream down")

    report = run_evals(_in_corpus("in", 3), Boom())
    assert report.recall_at_5 == 0.0
    assert all(r.error for r in report.results)
    assert report.passed is False


def test_report_serializes():
    report = EvalReport()
    payload = report.to_dict()
    assert payload["passed"] is False
    assert payload["thresholds"]["refusal_correctness"] == 1.0
