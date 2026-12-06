from __future__ import annotations

import argparse
import json
import sys
from collections.abc import Callable, Iterable
from dataclasses import dataclass, field
from pathlib import Path

from app.evals.test_cases import CASES, EvalCase

THRESHOLDS = {
    "recall_at_5": 0.8,
    "citation_validity": 0.9,
    "faithfulness": 0.8,
    "refusal_correctness": 1.0,
}

Pipeline = Callable[[str], dict]


@dataclass
class CaseResult:
    question: str
    in_corpus: bool
    recalled: bool = False
    faithful: bool = False
    valid_citations: bool = False
    refused: bool = False
    error: str | None = None


@dataclass
class EvalReport:
    results: list[CaseResult] = field(default_factory=list)
    recall_at_5: float = 0.0
    citation_validity: float = 0.0
    faithfulness: float = 0.0
    refusal_correctness: float = 0.0
    passed: bool = False

    def to_dict(self) -> dict:
        return {
            "recall_at_5": round(self.recall_at_5, 4),
            "citation_validity": round(self.citation_validity, 4),
            "faithfulness": round(self.faithfulness, 4),
            "refusal_correctness": round(self.refusal_correctness, 4),
            "passed": self.passed,
            "thresholds": THRESHOLDS,
            "cases": [r.__dict__ for r in self.results],
        }


def _valid_citation(citation: dict) -> bool:
    return bool(
        citation.get("chunk_id") and citation.get("document_id") and citation.get("filename")
    )


def _ratio(numerator: int, denominator: int) -> float:
    return numerator / denominator if denominator else 0.0


def run_evals(cases: Iterable[EvalCase], pipeline: Pipeline) -> EvalReport:
    report = EvalReport()
    in_corpus = [c for c in cases if c.expected_source_contains is not None]
    out_corpus = [c for c in cases if c.expected_source_contains is None]

    recalled = faithful = cited = out_refused = 0
    for case in cases:
        is_in_corpus = case.expected_source_contains is not None
        result = CaseResult(question=case.question, in_corpus=is_in_corpus)
        try:
            response = pipeline(case.question)
        except Exception as exc:  # noqa: BLE001 - a crashing case is a failed case
            result.error = f"{type(exc).__name__}: {exc}"
            report.results.append(result)
            continue

        citations = response.get("citations") or []
        if case.expected_source_contains is None:
            result.refused = response.get("grounded") is False and not citations
            out_refused += int(result.refused)
        else:
            haystack = " ".join(
                f"{c.get('filename', '')} {c.get('snippet', '')}" for c in citations[:5]
            ).lower()
            result.recalled = case.expected_source_contains.lower() in haystack
            result.faithful = bool(response.get("grounded")) and bool(
                response.get("answer", "").strip()
            )
            result.valid_citations = bool(citations) and all(
                _valid_citation(c) for c in citations
            )
            recalled += int(result.recalled)
            faithful += int(result.faithful)
            cited += int(result.valid_citations)
        report.results.append(result)

    report.recall_at_5 = _ratio(recalled, len(in_corpus))
    report.faithfulness = _ratio(faithful, len(in_corpus))
    report.citation_validity = _ratio(cited, len(in_corpus))
    report.refusal_correctness = _ratio(out_refused, len(out_corpus))
    report.passed = (
        report.recall_at_5 >= THRESHOLDS["recall_at_5"]
        and report.citation_validity >= THRESHOLDS["citation_validity"]
        and report.faithfulness >= THRESHOLDS["faithfulness"]
        and report.refusal_correctness >= THRESHOLDS["refusal_correctness"]
    )
    return report


def _cached_pipeline(cache_path: Path) -> Pipeline:
    raw = json.loads(cache_path.read_text(encoding="utf-8"))
    responses = {item["question"]: item["response"] for item in raw}

    def answer(question: str) -> dict:
        if question not in responses:
            raise KeyError(f"No cached response for: {question}")
        return responses[question]

    return answer


def _live_pipeline() -> Pipeline:
    from fastapi.testclient import TestClient

    from app.core.config import get_settings
    from app.main import create_app

    settings = get_settings()
    client = TestClient(create_app(settings))
    client.__enter__()

    def answer(question: str) -> dict:
        response = client.post(
            "/chat",
            json={"question": question},
            headers={"X-API-Key": settings.app_api_key},
        )
        response.raise_for_status()
        return response.json()

    return answer


def _print_table(report: EvalReport) -> None:
    print(f"{'metric':<22}{'score':>8}  {'target':>8}")
    for name in THRESHOLDS:
        print(f"{name:<22}{getattr(report, name):>8.3f}  {THRESHOLDS[name]:>8.2f}")
    print(f"{'PASSED':<22}{str(report.passed):>8}")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the RAG golden evaluation suite.")
    parser.add_argument(
        "--live",
        action="store_true",
        help="Call the real chat pipeline (needs API keys and an ingested corpus).",
    )
    parser.add_argument(
        "--cache",
        default="data/eval_cache.json",
        help="Cached responses for offline runs (default: data/eval_cache.json).",
    )
    parser.add_argument("--json", action="store_true", help="Print the full JSON report.")
    args = parser.parse_args(argv)

    if args.live:
        pipeline = _live_pipeline()
    elif Path(args.cache).exists():
        pipeline = _cached_pipeline(Path(args.cache))
    else:
        print(
            f"No eval cache at {args.cache}. Build it from live answers or run --live.",
            file=sys.stderr,
        )
        return 2
    report = run_evals(CASES, pipeline)
    _print_table(report)
    if args.json:
        print(json.dumps(report.to_dict(), indent=2))
    return 0 if report.passed else 1


if __name__ == "__main__":
    sys.exit(main())
