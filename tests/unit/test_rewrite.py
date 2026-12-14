import pytest

from app.agent.graph import build_graph
from app.agent.rewrite import is_referential
from app.retrieval.base import SearchHit


class RecordingRag:
    def __init__(self):
        self.queries: list[str] = []

    def retrieve(self, question, tenant_id="default"):
        self.queries.append(question)
        return [
            SearchHit(
                chunk_id="c1",
                document_id="d1",
                filename="policy.pdf",
                content="Refunds are processed within 30 days.",
                score=0.9,
            )
        ]


class ScriptedLLM:
    """Separates rewrite calls from answer/judge calls by their system prompt."""

    def __init__(self, rewrite: str = "How long are refunds?", fail_rewrite: bool = False):
        self.rewrite = rewrite
        self.fail_rewrite = fail_rewrite
        self.systems: list[str] = []
        self.max_tokens_seen: list[int | None] = []

    def complete(self, system: str, user: str, max_tokens: int | None = None) -> str:
        self.systems.append(system)
        self.max_tokens_seen.append(max_tokens)
        if system.lstrip().startswith("You rewrite follow-up questions"):
            if self.fail_rewrite:
                raise RuntimeError("rewrite backend down")
            return self.rewrite
        return "Refunds are processed within 30 days [c1]."


HISTORY = [
    {"role": "user", "content": "How long are refunds?"},
    {"role": "assistant", "content": "Refunds are processed within 30 days."},
]


def _is_rewrite(system: str) -> bool:
    return system.lstrip().startswith("You rewrite follow-up questions")


def test_referential_heuristic():
    assert is_referential("What about it?")
    assert is_referential("and shipping?")
    assert is_referential("How long?")
    assert is_referential("Do they cover shipping?")
    assert not is_referential("How long are refunds processed for customers?")
    assert not is_referential("")


@pytest.mark.asyncio
async def test_referent_question_is_rewritten_before_retrieval(settings):
    rag = RecordingRag()
    llm = ScriptedLLM(rewrite="How long are refunds?")
    graph = build_graph(rag, llm, settings)

    out = await graph.ainvoke(
        {"question": "What about it?", "history": HISTORY},
    )

    assert out["rewritten"] is True
    assert rag.queries == ["How long are refunds?"]
    assert any(_is_rewrite(system) for system in llm.systems)
    rewrite_index = next(i for i, s in enumerate(llm.systems) if _is_rewrite(s))
    assert llm.max_tokens_seen[rewrite_index] == 128


@pytest.mark.asyncio
async def test_standalone_question_is_not_rewritten(settings):
    rag = RecordingRag()
    llm = ScriptedLLM()
    graph = build_graph(rag, llm, settings)

    question = "How long are refunds processed for customers?"
    out = await graph.ainvoke({"question": question, "history": HISTORY})

    assert out["rewritten"] is False
    assert rag.queries == [question]
    assert not any(_is_rewrite(system) for system in llm.systems)


@pytest.mark.asyncio
async def test_no_history_means_no_rewrite(settings):
    rag = RecordingRag()
    llm = ScriptedLLM()
    graph = build_graph(rag, llm, settings)

    out = await graph.ainvoke({"question": "What about it?", "history": []})

    assert out["rewritten"] is False
    assert rag.queries == ["What about it?"]
    assert not any(_is_rewrite(system) for system in llm.systems)


@pytest.mark.asyncio
async def test_rewrite_failure_falls_back_to_raw_question(settings):
    rag = RecordingRag()
    llm = ScriptedLLM(fail_rewrite=True)
    graph = build_graph(rag, llm, settings)

    out = await graph.ainvoke({"question": "What about it?", "history": HISTORY})

    assert out["rewritten"] is False
    assert rag.queries == ["What about it?"]
    assert out["grounded"] is True


@pytest.mark.asyncio
async def test_rewrite_can_be_disabled(settings):
    disabled = settings.model_copy(update={"rewrite_enabled": False})
    rag = RecordingRag()
    llm = ScriptedLLM()
    graph = build_graph(rag, llm, disabled)

    await graph.ainvoke({"question": "What about it?", "history": HISTORY})

    assert rag.queries == ["What about it?"]
    assert not any(_is_rewrite(system) for system in llm.systems)


@pytest.mark.asyncio
async def test_history_reaches_the_answer_prompt(settings):
    rag = RecordingRag()
    llm = ScriptedLLM()
    graph = build_graph(rag, llm, settings)

    await graph.ainvoke(
        {
            "question": "How long are refunds processed for customers?",
            "history": HISTORY,
        }
    )

    answer_prompt = next(s for s in llm.systems if "internal company knowledge" in s)
    assert "User: How long are refunds?" in answer_prompt
    assert "Assistant: Refunds are processed within 30 days." in answer_prompt
    assert "context only, not evidence" in answer_prompt.lower()
