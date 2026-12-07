from app.agent.nodes import strip_unsupported


def test_unsupported_sentence_is_stripped():
    answer = "Refunds take 30 days [c1]. Refunds are never allowed [c2]."
    contexts = {
        "c1": "refunds are processed within 30 days",
        "c2": "shipping is free",
    }
    out, grounded = strip_unsupported(answer, contexts)
    assert "30 days" in out
    assert "never allowed" not in out
    assert grounded is False


def test_uncited_sentence_is_dropped():
    out, grounded = strip_unsupported("Plain claim. Refunds take 30 days [c1].",
                                      {"c1": "refunds take 30 days"})
    assert out.startswith("Refunds take 30 days")
    assert "Plain claim" not in out
    assert grounded is False


def test_all_supported_is_clean():
    out, grounded = strip_unsupported(
        "Refunds take 30 days [c1].", {"c1": "refunds take 30 days"}
    )
    assert grounded is True
    assert out == "Refunds take 30 days [c1]."


def test_trailing_citation_after_period_is_kept():
    out, grounded = strip_unsupported(
        "Refunds are processed within 30 days. [c1]",
        {"c1": "Refunds are processed within 30 days to the original payment method."},
    )
    assert grounded is True
    assert "30 days" in out
    assert "[c1]" in out


def test_multiple_trailing_citations_are_kept():
    out, grounded = strip_unsupported(
        "Refunds take 30 days. [c1][c2]",
        {"c1": "refunds take 30 days", "c2": "refunds are paid in 30 days"},
    )
    assert grounded is True
    assert "[c1][c2]" in out


def test_fullwidth_citation_brackets_are_normalized():
    out, grounded = strip_unsupported(
        "Passwords must be at least 14 characters long【c1】.",
        {"c1": "Passwords must be at least 14 characters long"},
    )
    assert grounded is True
    assert "14" in out
    assert "[c1]" in out


def test_grouped_citation_bracket_is_parsed():
    out, grounded = strip_unsupported(
        "Refunds take 30 days [c1, c2].",
        {"c1": "refunds take 30 days", "c2": "refunds are paid in 30 days"},
    )
    assert grounded is True
    assert "30 days" in out


def test_unicode_spaces_do_not_break_support_check():
    out, grounded = strip_unsupported(
        "Support is available Monday to Friday from\u202f09:00\u202fto\u202f17:00"
        "\u202fCentral European Time【c1】.",
        {"c1": "Support is available Monday to Friday from 09:00 to 17:00 Central European Time."},
    )
    assert grounded is True
    assert "17:00" in out.replace("\u202f", " ")


def test_invalid_citation_is_remapped_to_the_best_supporting_context():
    answer = "The annual learning budget is €1,500 per employee [c6]."
    contexts = {
        "c1": "Shipping is free for all orders.",
        "c2": (
            "Each employee has an annual learning budget of €1,500 and up to "
            "three learning days."
        ),
    }

    out, fully_supported = strip_unsupported(answer, contexts)

    assert out == "The annual learning budget is €1,500 per employee [c2]."
    # A repaired citation must still be verified by the LLM judge.
    assert fully_supported is False


def test_valid_but_wrong_citation_is_remapped_when_another_chunk_supports_it():
    answer = "Your salary change appears in the March payroll [c4]."
    contexts = {
        "c1": "Salary changes are reflected in the March payroll.",
        "c4": "The Berlin hotel limit is €180 per night.",
    }

    out, fully_supported = strip_unsupported(answer, contexts)

    assert out == "Your salary change appears in the March payroll [c1]."
    assert fully_supported is False


def test_invalid_citation_is_not_remapped_without_support():
    out, grounded = strip_unsupported(
        "The CEO earns €9,000,000 [c6].",
        {"c1": "Refunds are processed within 30 days."},
    )

    assert out == ""
    assert grounded is False


def test_numeric_claim_is_not_grounded_by_filler_overlap():
    # Deliberately contains many shared filler words but the key number is wrong.
    out, grounded = strip_unsupported(
        "The annual learning budget is €9,000,000 per employee [c6].",
        {"c1": "Each employee has an annual learning budget of €1,500 per year."},
    )

    assert out == ""
    assert grounded is False


class _JudgeLLM:
    def __init__(self, verdict: str) -> None:
        self.verdict = verdict

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        return self.verdict


async def test_ground_check_refuses_when_the_judge_rejects(settings):
    from app.agent.nodes import REFUSAL, make_nodes

    nodes = make_nodes(None, _JudgeLLM("UNSUPPORTED"), settings)
    out = await nodes["ground_check"](
        {
            "answer": "Refunds take 30 days [c1]. The CEO earns millions [c1].",
            "contexts": {"c1": "Refunds are processed within 30 days."},
            "citations": [{"citation_id": "c1", "chunk_id": "x"}],
        }
    )

    assert out["grounded"] is False
    assert out["answer"] == REFUSAL
    assert out["citations"] == []


async def test_ground_check_returns_only_cited_sources(settings):
    from app.agent.nodes import make_nodes

    nodes = make_nodes(None, _JudgeLLM("SUPPORTED"), settings)
    out = await nodes["ground_check"](
        {
            "answer": "Refunds take 30 days [c1].",
            "contexts": {
                "c1": "Refunds are processed within 30 days.",
                "c2": "Shipping is free for all orders.",
            },
            "citations": [
                {"citation_id": "c1", "chunk_id": "x"},
                {"citation_id": "c2", "chunk_id": "y"},
            ],
        }
    )

    assert out["grounded"] is True
    assert [c["citation_id"] for c in out["citations"]] == ["c1"]


class _TimeoutLLM:
    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        import httpx

        raise httpx.TimeoutException("judge timed out")


async def test_ground_check_falls_back_to_lexical_on_provider_timeout(settings):
    from app.agent.nodes import make_nodes

    nodes = make_nodes(None, _TimeoutLLM(), settings)
    out = await nodes["ground_check"](
        {
            "answer": "Refunds take 30 days [c1]. The CEO earns millions [c1].",
            "contexts": {"c1": "Refunds are processed within 30 days."},
            "citations": [{"citation_id": "c1", "chunk_id": "x"}],
        }
    )

    assert out["grounded"] is True
    assert out["answer"] == "Refunds take 30 days [c1]."
    assert [c["citation_id"] for c in out["citations"]] == ["c1"]
