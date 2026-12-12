"""The LangGraph graph: nodes, the two routing decisions, and the checkpointer.

Shape:

    START -> read_request -> assess_clarity
                                |          \\
                        (ambiguous)        (clear)
                                v          v
                            clarify -> plan_search -> fetch_postings
                                          ^                 |
                                          |        (not enough postings)
                                          +------ broaden_search
                                                            |
                                                   (enough postings)
                                                            v
                                            fan_out_batches --Send--> analyse_batch (parallel)
                                                                              |
                                                                        summarise -> END
"""
from __future__ import annotations

from langgraph.checkpoint.memory import MemorySaver
from langgraph.graph import END, START, StateGraph

from .nodes import (
    analyse_batch,
    assess_clarity,
    broaden_search,
    clarify,
    batch_sends,
    fetch_postings,
    plan_search,
    read_request,
    refine_request,
    summarise,
)
from .state import GraphState

MIN_USEFUL_POSTINGS = 15   # fewer than this and the search is worth widening
MAX_BROADEN_ROUNDS = 2     # the assessment asks for at most two retries


def route_after_clarity(state: GraphState) -> str:
    """Decision 1: pause and ask, or go straight to planning."""
    return "clarify" if state.get("questions") else "plan_search"


def route_after_fetch(state: GraphState):
    """Decision 2: broaden and fetch again, or fan out the analysis.

    Returns either a node name or a list of Send objects. Sends are only legal
    from a conditional edge, which is why the fan-out lives here.
    """
    have = len(state.get("postings", []))
    target = state.get("plan", {}).get("target_postings", 60)
    rounds = state.get("broaden_rounds", 0)
    enough = have >= min(target, MIN_USEFUL_POSTINGS) or rounds >= MAX_BROADEN_ROUNDS
    return batch_sends(state) if enough else "broaden_search"


def build_graph(checkpointer=None):
    """Compile the graph. The checkpointer is what lets a paused run resume on the same thread."""
    graph = StateGraph(GraphState)
    graph.add_node("read_request", read_request)
    graph.add_node("assess_clarity", assess_clarity)
    graph.add_node("clarify", clarify)
    graph.add_node("refine_request", refine_request)
    graph.add_node("plan_search", plan_search)
    graph.add_node("fetch_postings", fetch_postings)
    graph.add_node("broaden_search", broaden_search)
    graph.add_node("analyse_batch", analyse_batch)
    graph.add_node("summarise", summarise)

    graph.add_edge(START, "read_request")
    graph.add_edge("read_request", "assess_clarity")
    graph.add_conditional_edges(
        "assess_clarity",
        route_after_clarity,
        {"clarify": "clarify", "plan_search": "plan_search"},
    )
    graph.add_edge("clarify", "refine_request")
    graph.add_edge("refine_request", "plan_search")
    graph.add_edge("plan_search", "fetch_postings")
    graph.add_conditional_edges("fetch_postings", route_after_fetch, ["broaden_search", "analyse_batch"])
    graph.add_edge("broaden_search", "fetch_postings")
    graph.add_edge("analyse_batch", "summarise")
    graph.add_edge("summarise", END)

    return graph.compile(checkpointer=checkpointer or MemorySaver())
