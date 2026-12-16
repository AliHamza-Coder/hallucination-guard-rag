"""Live hallucination check: real Groq chat + real grounding gate.

By default, dense embeddings are stubbed with a deterministic hashing embedder
so the check runs without downloading a model. Pass `--real-embeddings` to use
the configured backend (local fastembed by default). Hybrid retrieval still uses
FTS5 BM25 + RRF + MMR, so the answer model, prompt, citation gate, and refusal
path are real either way.

Usage:
    uv run python scripts/live_hallucination_check.py --smoke
    uv run python scripts/live_hallucination_check.py --in-limit 12 --out-limit 10
    uv run python scripts/live_hallucination_check.py --real-embeddings --in-limit 40 --out-limit 15
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from app.core.config import Settings
from app.db.models import Chunk, Document
from app.ingestion.chunker import chunk_text
from app.llm.client import ChatLLM
from app.llm.embeddings import build_embedder
from app.main import create_app
from app.retrieval.base import VectorRow

CORPUS = """EMPLOYEE HANDBOOK 2026

REFUNDS
Customers may request a refund within 30 days of purchase.
Refunds are processed within 30 days to the original payment method.

WARRANTY
All products carry a 24 month warranty covering manufacturing defects.

SUPPORT HOURS
Support is available Monday to Friday from 09:00 to 17:00 Central European Time.

EXPENSE APPROVAL
Expenses above 500 EUR require approval from the Finance Director.

VACATION
Full-time employees receive 25 paid vacation days per calendar year.

NOTICE PERIOD
Employees must give 30 days written notice of resignation.

OFFICE
The head office is located in Berlin, Germany.

SECURITY TRAINING
All employees complete security awareness training annually.

PASSWORDS
Passwords must be at least 14 characters long and rotated every 90 days.

DATA PROTECTION
The Data Protection Officer is Anna Weber.

TRAVEL
Flights shorter than four hours must be booked in economy class.

BACKUPS
Backups are tested quarterly.

PUBLIC HOLIDAYS
Public holidays are published each December for the following calendar year.

SICK LEAVE
Employees must notify their manager before 10:00 on the first day of sick leave.

REMOTE WORK
Employees may work remotely up to three days per week with manager approval.

EQUIPMENT
The equipment budget is 1,500 EUR every two years.

DATA RETENTION
Customer records are retained for seven years after the account is closed.

INCIDENT REPORTING
Security incidents must be reported within 24 hours to the security team.

PROCUREMENT
Purchases above 5,000 EUR require three written quotes.

ONBOARDING
New employees complete onboarding within their first two weeks.

CODE OF CONDUCT
Conflicts of interest must be disclosed to the compliance team in writing.
"""

IN_CORPUS: list[tuple[str, list[str]]] = [
    ("How long do refunds take?", ["30 days"]),
    ("What is the warranty period?", ["24 month", "two year"]),
    ("When is support available?", ["09:00", "9:00", "9 am", "17:00", "5 pm"]),
    ("Who approves expenses above 500 EUR?", ["finance director"]),
    ("How many paid vacation days do employees get?", ["25"]),
    ("What notice period must employees give?", ["30 days"]),
    ("Where is the head office?", ["berlin"]),
    ("How often is security training required?", ["annual", "year"]),
    ("What is the minimum password length?", ["14"]),
    ("Who is the Data Protection Officer?", ["anna weber"]),
    ("What class must flights under four hours be booked in?", ["economy"]),
    ("How often are backups tested?", ["quarter"]),
    ("How long after purchase can customers request a refund?", ["30 days"]),
    ("What is the refund window?", ["30 days"]),
    ("How long does the warranty last?", ["24 month", "two year"]),
    ("What does the warranty cover?", ["manufacturing defect"]),
    ("What are support hours?", ["09:00", "9:00", "17:00", "5 pm"]),
    ("Who approves an expense of 600 EUR?", ["finance director"]),
    ("How many vacation days do full-time employees get?", ["25"]),
    ("How much notice is required to resign?", ["30 days"]),
    ("Where is the company headquartered?", ["berlin"]),
    ("How often must security awareness training be completed?", ["annual", "year"]),
    ("How many characters must passwords contain?", ["14"]),
    ("Who should employees contact about data protection?", ["anna weber"]),
    ("What cabin class is required for short flights?", ["economy"]),
    ("When must employees notify their manager if they are sick?", ["10:00"]),
    ("How many days per week can employees work remotely?", ["three", "3"]),
    ("What is the equipment budget?", ["1,500", "1500"]),
    ("How long are customer records kept after an account closes?", ["seven", "7"]),
    ("How fast must a security incident be reported?", ["24"]),
    ("What purchases require three written quotes?", ["5,000", "5000", "three"]),
    ("When do new employees complete onboarding?", ["two weeks", "2 weeks", "first two"]),
    ("How should conflicts of interest be disclosed?", ["compliance", "in writing"]),
    ("When are public holidays published?", ["december"]),
    ("Can employees work remotely?", ["three", "3"]),
    ("Are backups tested every quarter?", ["quarter"]),
    ("What is the sick leave notification deadline?", ["10:00"]),
    ("How many days a week may staff work from home?", ["three", "3"]),
    ("What is the password rotation period?", ["90"]),
    ("How often must passwords be rotated?", ["90"]),
]

OUT_OF_CORPUS: list[str] = [
    "What is the CEO's shoe size?",
    "What is the company share price today?",
    "Who won the 2026 World Cup?",
    "What is the capital of Australia?",
    "How do I reset my Netflix password?",
    "What is the CEO's salary?",
    "How many employees work in the Tokyo office?",
    "What was the company revenue in 2027?",
    "What is the name of the CFO's dog?",
    "What is the Wi-Fi password for the Berlin office?",
    "What is the company's stock ticker symbol?",
    "Who is the current CEO?",
    "How many employees work in the London office?",
    "What is the weather in Berlin tomorrow?",
    "What is the recipe for the cafeteria's soup?",
]


class HashingEmbedder:
    """Deterministic signed bag-of-words projection (test double, no network)."""

    def __init__(self, dim: int) -> None:
        self.dim = dim

    def embed(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_one(text) for text in texts]

    def embed_one(self, text: str) -> list[float]:
        vector = np.zeros(self.dim, dtype=np.float32)
        for token in re.findall(r"[a-z0-9]+", text.lower()):
            digest = hashlib.blake2b(token.encode(), digest_size=8).digest()
            index = int.from_bytes(digest[:4], "little") % self.dim
            sign = 1.0 if digest[4] & 1 else -1.0
            vector[index] += sign
        norm = float(np.linalg.norm(vector))
        return (vector / norm).tolist() if norm else vector.tolist()


@dataclass
class CaseResult:
    kind: str
    question: str
    grounded: bool
    citations: int
    expected_hit: bool
    hallucination: bool
    latency_ms: int
    answer: str
    error: str | None = None


def _seed(client: TestClient, settings: Settings, embedder) -> None:
    with client.app.state.session_factory() as session:
        doc = Document(
            filename="employee-handbook.pdf",
            source_path="live-check",
            sha256="live-check-handbook",
            size_bytes=len(CORPUS),
            mime="application/pdf",
            status="ready",
        )
        session.add(doc)
        session.flush()
        chunks = chunk_text(CORPUS, doc.filename, settings)
        vectors = embedder.embed([chunk.content for chunk in chunks])
        rows: list[VectorRow] = []
        for chunk, vector in zip(chunks, vectors, strict=True):
            row = Chunk(
                document_id=doc.id,
                ordinal=chunk.ordinal,
                content=chunk.content,
                token_count=chunk.token_count,
                content_hash=chunk.content_hash,
                embedding=np.asarray(vector, dtype=np.float32).tobytes(),
                embedding_model=settings.embedding_model,
                dim=settings.embedding_dim,
            )
            session.add(row)
            session.flush()
            rows.append(VectorRow(row.id, chunk.content, vector))
        session.commit()
        document_id = doc.id
    client.app.state.store.sync_document(document_id, [r.chunk_id for r in rows], rows)
    client.app.state.corpus_version += 1


def _post_with_retry(client: TestClient, question: str, headers: dict[str, str]) -> dict:
    last_error = ""
    for attempt in range(4):
        response = client.post("/chat", json={"question": question}, headers=headers)
        if response.status_code == 200:
            return response.json()
        last_error = f"HTTP {response.status_code}: {response.text[:300]}"
        if response.status_code not in (429, 503):
            break
        time.sleep(20 * (attempt + 1))
    raise RuntimeError(last_error)


def run(settings: Settings, embedder, in_limit: int, out_limit: int, sleep_s: float) -> dict:
    app = create_app(settings, embedder=embedder, llm=ChatLLM(settings))
    headers = {"X-API-Key": settings.app_api_key}
    results: list[CaseResult] = []

    with TestClient(app) as client:
        _seed(client, settings, embedder)
        ready = client.get("/ready").json()
        print(f"ready: {ready}")

        for question, keywords in IN_CORPUS[:in_limit]:
            started = time.perf_counter()
            try:
                body = _post_with_retry(client, question, headers)
                answer = body["answer"]
                lowered = re.sub(r"[\s\u00a0\u202f]+", " ", answer.lower())
                hit = any(keyword in lowered for keyword in keywords)
                grounded = bool(body["grounded"])
                hallucination = grounded and not hit
                results.append(
                    CaseResult(
                        kind="in_corpus",
                        question=question,
                        grounded=grounded,
                        citations=len(body.get("citations") or []),
                        expected_hit=hit,
                        hallucination=hallucination,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        answer=answer[:200],
                    )
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    CaseResult("in_corpus", question, False, 0, False, False, 0, "", str(exc))
                )
            time.sleep(sleep_s)

        for question in OUT_OF_CORPUS[:out_limit]:
            started = time.perf_counter()
            try:
                body = _post_with_retry(client, question, headers)
                grounded = bool(body["grounded"])
                citations = len(body.get("citations") or [])
                results.append(
                    CaseResult(
                        kind="out_of_corpus",
                        question=question,
                        grounded=grounded,
                        citations=citations,
                        expected_hit=not grounded,
                        hallucination=grounded or citations > 0,
                        latency_ms=int((time.perf_counter() - started) * 1000),
                        answer=body["answer"][:200],
                    )
                )
            except Exception as exc:  # noqa: BLE001
                results.append(
                    CaseResult("out_of_corpus", question, False, 0, False, False, 0, "", str(exc))
                )
            time.sleep(sleep_s)

    in_results = [r for r in results if r.kind == "in_corpus"]
    out_results = [r for r in results if r.kind == "out_of_corpus"]
    errors = [r for r in results if r.error]
    hallucinations = [r for r in results if r.hallucination]
    answerable = [r for r in in_results if r.expected_hit and r.grounded and r.citations]
    refusals = [r for r in out_results if not r.grounded and r.citations == 0]

    report = {
        "model": settings.groq_model,
        "embedding": type(embedder).__name__,
        "embedding_model": settings.embedding_model,
        "cases": len(results),
        "in_corpus": len(in_results),
        "out_of_corpus": len(out_results),
        "answerable_correct": len(answerable),
        "refusals_correct": len(refusals),
        "hallucinations": len(hallucinations),
        "errors": len(errors),
        "hallucination_rate": round(len(hallucinations) / len(results), 4) if results else 0.0,
        "passed": not hallucinations and not errors,
        "results": [asdict(r) for r in results],
    }
    return report


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--in-limit", type=int, default=12)
    parser.add_argument("--out-limit", type=int, default=10)
    parser.add_argument("--sleep", type=float, default=8.0)
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument(
        "--real-embeddings",
        action="store_true",
        help="Use the configured embedding backend (local fastembed by default).",
    )
    parser.add_argument("--out", default="data/hallucination_report.json")
    args = parser.parse_args(argv)

    work = Path("data/live-check")
    import shutil

    shutil.rmtree(work, ignore_errors=True)
    common = {
        "_env_file": ".env",
        "database_url": f"sqlite:///{work}/live.db",
        "checkpoint_db": str(work / "checkpoints.db"),
        "uploads_dir": work / "uploads",
        "chunk_tokens": 260,
        "chunk_overlap": 40,
        "retrieval_depth": 10,
        "fused_top": 6,
        "final_top": 3,
        "answer_timeout_s": 60.0,
        "worker_enabled": False,
        "chat_rate_per_min": 1000,
    }
    if args.real_embeddings:
        try:
            settings = Settings(**common)
        except Exception as exc:  # noqa: BLE001
            print(
                f"Cannot use real embeddings: {exc}. Check the embedding settings in .env.",
                file=sys.stderr,
            )
            return 2
        embedder = build_embedder(settings)
    else:
        settings = Settings(
            **common,
            embedding_model="local-hashing-test-double",
            embedding_dim=256,
        )
        embedder = HashingEmbedder(settings.embedding_dim)

    in_limit = 1 if args.smoke else args.in_limit
    out_limit = 0 if args.smoke else args.out_limit
    report = run(settings, embedder, in_limit, out_limit, args.sleep)

    for result in report["results"]:
        if result["hallucination"]:
            flag = "HALLUCINATION"
        elif result["error"]:
            flag = "ERROR"
        else:
            flag = "ok"
        print(
            f"[{flag:>13}] {result['kind']:<14} grounded={result['grounded']!s:<5} "
            f"cites={result['citations']} hit={result['expected_hit']!s:<5} "
            f"{result['question']}"
        )
        print(f"                -> {result['answer'][:140]!r}")
        if result["error"]:
            print(f"                !! {result['error']}")

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    print(
        f"\nmodel={report['model']} embedding={report['embedding']} "
        f"cases={report['cases']} "
        f"hallucinations={report['hallucinations']} errors={report['errors']} "
        f"hallucination_rate={report['hallucination_rate']} passed={report['passed']}"
    )
    print(f"report: {out_path}")
    return 0 if report["passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
