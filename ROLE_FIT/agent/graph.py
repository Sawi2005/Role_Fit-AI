"""
Builds the LangGraph StateGraph for the JD-Fit Analyzer.

Graph shape:

    START -> plan -> research -> analyze -> write -> critique -+
                                              ^                 |
                                              |--(needs_work)---+
                                              |
                                              +--(approved / max retries)--> finalize -> END
"""

from langgraph.graph import StateGraph, END

from agent.state import AgentState
from agent.nodes import (
    planner_node,
    research_node,
    analyze_node,
    write_node,
    critique_node,
    finalize_node,
    route_after_critique,
)


def build_graph():
    graph = StateGraph(AgentState)

    graph.add_node("plan", planner_node)
    graph.add_node("research", research_node)
    graph.add_node("analyze", analyze_node)
    graph.add_node("write", write_node)
    graph.add_node("critique", critique_node)
    graph.add_node("finalize", finalize_node)

    graph.set_entry_point("plan")

    graph.add_edge("plan", "research")
    graph.add_edge("research", "analyze")
    graph.add_edge("analyze", "write")
    graph.add_edge("write", "critique")

    # This is the loop: critique decides whether we go back to "write"
    # (refine) or move on to "finalize".
    graph.add_conditional_edges(
        "critique",
        route_after_critique,
        {
            "write": "write",
            "finalize": "finalize",
        },
    )

    graph.add_edge("finalize", END)

    return graph.compile()
