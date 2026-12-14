from __future__ import annotations

from app.agent.claims import parse_verdicts, split_claims, verify_claims
from app.agent.nodes import make_nodes


class _VerdictLLM:
    def __init__(self, verdicts: str = "1 SUPPORTED", judge: str = "SUPPORTED") -> None:
        self.verdicts = verdicts
        self.judge = judge
        self.systems: list[str] = []

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        self.systems.append(system)
        if system.startswith("You verify whether each claim"):
            return self.verdicts
        return self.judge


class _BrokenLLM:
    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        raise RuntimeError("provider down")


def test_split_claims_keeps_citations():
    claims = split_claims("Refunds take 30 days [c1]. Shipping is free [c2].")
    assert claims == ["Refunds take 30 days [c1].", "Shipping is free [c2]."]


def test_parse_verdicts_accepts_common_shapes():
    raw = "1. SUPPORTED\n2) UNSUPPORTED\n3: SUPPORTED"
    assert parse_verdicts(raw, 3) == [True, False, True]


def test_parse_verdicts_rejects_missing_lines():
    assert parse_verdicts("1 SUPPORTED", 2) is None


async def test_verify_claims_returns_unsupported_claims():
    contexts = {"c1": "Refunds take 30 days. Shipping is free."}
    claims = ["Refunds take 30 days [c1].", "Shipping costs 99 EUR [c1]."]
    unsupported = await verify_claims(
        claims, contexts, _VerdictLLM("1 SUPPORTED\n2 UNSUPPORTED"), timeout=5, max_claims=8
    )
    assert unsupported == {"Shipping costs 99 EUR [c1]."}


async def test_verify_claims_keeps_lexical_result_on_failure():
    unsupported = await verify_claims(
        ["Refunds take 30 days [c1]."],
        {"c1": "Refunds take 30 days."},
        _BrokenLLM(),
        timeout=1,
        max_claims=8,
    )
    assert unsupported == set()


async def test_verify_claims_ignores_unparseable_output():
    unsupported = await verify_claims(
        ["Refunds take 30 days [c1]."],
        {"c1": "Refunds take 30 days."},
        _VerdictLLM("I think it is fine."),
        timeout=5,
        max_claims=8,
    )
    assert unsupported == set()


async def test_ground_check_drops_a_claim_rejected_by_the_verifier(settings):
    enabled = settings.model_copy(update={"claim_verify_enabled": True})
    llm = _VerdictLLM(verdicts="1 SUPPORTED\n2 UNSUPPORTED")
    nodes = make_nodes(None, llm, enabled)

    out = await nodes["ground_check"](
        {
            "answer": "Refunds take 30 days [c1]. Shipping costs 99 EUR [c1].",
            "contexts": {"c1": "Refunds take 30 days. Shipping is free."},
            "citations": [{"citation_id": "c1", "chunk_id": "x"}],
        }
    )

    assert out["grounded"] is True
    assert out["answer"] == "Refunds take 30 days [c1]."
    assert "99 EUR" not in out["answer"]
    assert [c["citation_id"] for c in out["citations"]] == ["c1"]


async def test_ground_check_refuses_when_every_claim_is_rejected(settings):
    enabled = settings.model_copy(update={"claim_verify_enabled": True})
    llm = _VerdictLLM(verdicts="1 UNSUPPORTED")
    nodes = make_nodes(None, llm, enabled)

    out = await nodes["ground_check"](
        {
            "answer": "Refunds take 30 days [c1].",
            "contexts": {"c1": "Refunds take 30 days."},
            "citations": [{"citation_id": "c1", "chunk_id": "x"}],
        }
    )

    assert out["grounded"] is False
    assert out["citations"] == []


async def test_claim_verification_is_off_by_default(settings):
    llm = _VerdictLLM(verdicts="1 UNSUPPORTED")
    nodes = make_nodes(None, llm, settings)

    out = await nodes["ground_check"](
        {
            "answer": "Refunds take 30 days [c1].",
            "contexts": {"c1": "Refunds take 30 days."},
            "citations": [{"citation_id": "c1", "chunk_id": "x"}],
        }
    )

    assert out["grounded"] is True
    assert not any(system.startswith("You verify whether each claim") for system in llm.systems)
