from app.agent.graph import build_graph
from app.retrieval.base import SearchHit


class FakeRag:
    def retrieve(self, question, tenant_id="default"):
        return [
            SearchHit(
                chunk_id="c1",
                document_id="d1",
                filename="policy.pdf",
                content="Refunds are processed within 30 days.",
                score=0.9,
            )
        ]


class EmptyRag:
    def retrieve(self, question, tenant_id="default"):
        return []


class FakeLLM:
    def complete(self, system, user):
        return "Refunds are processed within 30 days [c1]."


async def test_graph_returns_cited_answer(settings):
    graph = build_graph(FakeRag(), FakeLLM(), settings)
    out = await graph.ainvoke({"question": "How long are refunds?"}, {"recursion_limit": 8})
    assert out["grounded"] is True
    assert out["answer"] == "Refunds are processed within 30 days [c1]."
    assert out["citations"][0]["chunk_id"] == "c1"


async def test_graph_refuses_when_no_chunks(settings):
    graph = build_graph(EmptyRag(), FakeLLM(), settings)
    out = await graph.ainvoke({"question": "unrelated question"}, {"recursion_limit": 8})
    assert out["grounded"] is False
    assert "knowledge base" in out["answer"].lower()
    assert out["citations"] == []


class EmptyLLM:
    def complete(self, system, user):
        return ""


async def test_empty_model_answer_is_not_grounded(settings):
    graph = build_graph(FakeRag(), EmptyLLM(), settings)
    out = await graph.ainvoke({"question": "How long are refunds?"}, {"recursion_limit": 8})
    assert out["grounded"] is False
    assert "knowledge base" in out["answer"].lower()
