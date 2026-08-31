"""
Shared state for the JD-Fit Analyzer LangGraph pipeline.

Every node in the graph reads from and writes to this single state object.
Think of it as the shared whiteboard all agents look at and update.
"""

from typing import TypedDict, List, Optional


class AgentState(TypedDict):
    # ---- inputs (set once, at the start) ----
    resume_text: str
    jd_text: str

    # ---- filled in by the "planner" node ----
    plan: str

    # ---- filled in by the "research" node ----
    jd_requirements: str       # extracted skills / requirements from the JD
    resume_highlights: str     # extracted relevant experience from the resume

    # ---- filled in by the "analyze" node ----
    fit_analysis: str          # gap analysis: what matches, what's missing

    # ---- filled in by the "write" node ----
    draft_report: str          # the human-readable recommendation report

    # ---- filled in by the "critique" node ----
    critique_feedback: str     # "APPROVED" or a list of issues to fix
    is_approved: bool

    # ---- bookkeeping ----
    refine_count: int          # how many refinement loops have run
    max_refines: int           # safety cap so the loop can't run forever

    # ---- final output ----
    final_report: str
