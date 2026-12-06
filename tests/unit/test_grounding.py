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
