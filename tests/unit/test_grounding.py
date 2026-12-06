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
