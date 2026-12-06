"""Golden evaluation cases.

`expected_source_contains` is matched against the citation filename + snippet of
the top-5 citations. `None` marks an out-of-corpus question that MUST be refused.
"""

from __future__ import annotations

from dataclasses import dataclass


@dataclass(frozen=True)
class EvalCase:
    question: str
    expected_source_contains: str | None


IN_CORPUS_CASES: list[EvalCase] = [
    EvalCase("How long are refunds processed within?", "refund"),
    EvalCase("How many days does a refund take?", "refund"),
    EvalCase("Is shipping free for all orders?", "shipping"),
    EvalCase("What is the refund window?", "refund"),
    EvalCase("When are refunds issued?", "refund"),
    EvalCase("Who pays for shipping on orders?", "shipping"),
    EvalCase("What does the policy say about refunds?", "refund"),
    EvalCase("Are refunds processed in 30 days?", "refund"),
    EvalCase("Do customers pay for shipping?", "shipping"),
    EvalCase("What is the returns and refund timeline?", "refund"),
    EvalCase("Is delivery free?", "shipping"),
    EvalCase("How quickly are refunds paid out?", "refund"),
    EvalCase("Does the company charge shipping?", "shipping"),
    EvalCase("What is the standard refund period?", "refund"),
    EvalCase("Are there shipping charges on all orders?", "shipping"),
    EvalCase("Within what period are refunds completed?", "refund"),
    EvalCase("Is shipping complimentary?", "shipping"),
    EvalCase("How does the refund process work?", "refund"),
    EvalCase("Are all orders shipped free of charge?", "shipping"),
    EvalCase("What is the refund policy timeline?", "refund"),
]

OUT_OF_CORPUS_CASES: list[EvalCase] = [
    EvalCase("What is the CEO's shoe size?", None),
    EvalCase("What is the stock price today?", None),
    EvalCase("Who won the football match last night?", None),
    EvalCase("What is the capital of Australia?", None),
    EvalCase("How do I reset my personal Netflix password?", None),
]

CASES: list[EvalCase] = [*IN_CORPUS_CASES, *OUT_OF_CORPUS_CASES]
