from __future__ import annotations

from app.evals.test_cases import (
    CASES,
    IN_CORPUS_CASES,
    OUT_OF_CORPUS_CASES,
)
from scripts.live_hallucination_check import (
    CORPUS,
    IN_CORPUS,
    OUT_OF_CORPUS,
)


def test_golden_set_shape():
    assert len(IN_CORPUS_CASES) == 30
    assert len(OUT_OF_CORPUS_CASES) == 10
    assert len(CASES) == 40
    questions = [case.question for case in CASES]
    assert len(questions) == len(set(questions))
    assert all(case.expected_source_contains for case in IN_CORPUS_CASES)
    assert all(case.expected_source_contains is None for case in OUT_OF_CORPUS_CASES)


def test_live_check_corpus_and_cases_are_expanded():
    assert len(IN_CORPUS) == 40
    assert len(OUT_OF_CORPUS) == 15
    questions = [question for question, _ in IN_CORPUS] + list(OUT_OF_CORPUS)
    assert len(questions) == len(set(questions))
    assert len(CORPUS) > 1000
    assert all(keywords for _, keywords in IN_CORPUS)
