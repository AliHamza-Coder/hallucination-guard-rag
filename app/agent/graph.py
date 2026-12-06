from __future__ import annotations

from langgraph.graph import END, START, StateGraph
from langgraph.types import RetryPolicy, TimeoutPolicy

from app.agent.nodes import make_nodes, retryable
from app.agent.state import AgentState
from app.core.config import Settings
from app.llm.client import ChatLLM
from app.services.rag_service import RagService


def build_graph(
    rag: RagService,
    llm: ChatLLM,
    settings: Settings,
    checkpointer=None,
):
    nodes = make_nodes(rag, llm, settings)
    builder = StateGraph(AgentState)
    builder.set_node_defaults(
        retry_policy=RetryPolicy(max_attempts=3, retry_on=retryable),
        # No idle_timeout: responses are not streamed, so "no progress" would
        # fire on a slow but healthy model call.
        timeout=TimeoutPolicy(run_timeout=settings.answer_timeout_s),
    )
    builder.add_node("rewrite", nodes["rewrite"])
    builder.add_node("retrieve", nodes["retrieve"])
    builder.add_node("answer", nodes["answer"])
    builder.add_node("ground_check", nodes["ground_check"])
    builder.add_node("no_answer", nodes["no_answer"])

    builder.add_edge(START, "rewrite")
    builder.add_edge("rewrite", "retrieve")
    builder.add_conditional_edges(
        "retrieve",
        lambda state: "answer" if state.get("contexts") else "no_answer",
        {"answer": "answer", "no_answer": "no_answer"},
    )
    builder.add_edge("answer", "ground_check")
    builder.add_edge("ground_check", END)
    builder.add_edge("no_answer", END)
    return builder.compile(checkpointer=checkpointer)
