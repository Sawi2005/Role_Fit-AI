"""
Node functions for the JD-Fit Analyzer.

Each function takes the current AgentState, does one focused job using the
LLM, and returns a dict of the fields it updated. LangGraph merges that dict
back into the shared state automatically.

Pipeline shape:

    plan -> research -> analyze -> write -> critique --(approved)--> END
                                        ^                  |
                                        |__(needs_work)____|

The critique node is what turns this from a simple "chain" into a real
agentic loop: the writer's output gets checked before it's ever shown to
the user, and can be sent back for a rewrite.
"""

from agent.state import AgentState
from agent.llm import get_llm


def planner_node(state: AgentState) -> dict:
    """Read the resume + JD and lay out a short plan for how to evaluate fit."""
    llm = get_llm()
    prompt = f"""You are a career-strategy planner. You are given a candidate's
resume and a job description (JD). Before any analysis is done, write a short
3-4 step PLAN describing how you will evaluate this candidate's fit for the role.

Do not do the analysis yet. Just output the plan as a numbered list.

RESUME:
{state['resume_text']}

JOB DESCRIPTION:
{state['jd_text']}
"""
    response = llm.invoke(prompt)
    return {"plan": response.content}


def research_node(state: AgentState) -> dict:
    """Extract structured requirements from the JD and relevant highlights from the resume."""
    llm = get_llm()

    jd_prompt = f"""Extract the key requirements from this job description as a
clean bullet list. Group them under: Required Skills, Nice-to-have Skills,
Responsibilities, and Eligibility Criteria (if mentioned). Be concise.

JOB DESCRIPTION:
{state['jd_text']}
"""
    jd_requirements = llm.invoke(jd_prompt).content

    resume_prompt = f"""Extract the candidate's most relevant skills, projects,
and experience from this resume as a clean bullet list. Focus on anything that
could relate to a technical/analytical/engineering role. Be concise.

RESUME:
{state['resume_text']}
"""
    resume_highlights = llm.invoke(resume_prompt).content

    return {
        "jd_requirements": jd_requirements,
        "resume_highlights": resume_highlights,
    }


def analyze_node(state: AgentState) -> dict:
    """Compare JD requirements against resume highlights to find matches and gaps."""
    llm = get_llm()
    prompt = f"""You are a technical recruiter. Compare the candidate's background
against the job's requirements. Produce a clear fit analysis with three sections:

1. STRONG MATCHES — requirements clearly met, with evidence from the resume
2. PARTIAL MATCHES — related experience that doesn't fully cover the requirement
3. GAPS — requirements with no supporting evidence in the resume

PLAN (for context):
{state['plan']}

JOB REQUIREMENTS:
{state['jd_requirements']}

CANDIDATE HIGHLIGHTS:
{state['resume_highlights']}
"""
    response = llm.invoke(prompt)
    return {"fit_analysis": response.content}


def write_node(state: AgentState) -> dict:
    """Turn the fit analysis into a polished, actionable report for the candidate."""
    llm = get_llm()

    revision_note = ""
    if state.get("critique_feedback") and not state.get("is_approved", True):
        revision_note = f"""
IMPORTANT: A reviewer already checked an earlier draft of this report and found
issues. You MUST fix them in this version. Reviewer feedback:
{state['critique_feedback']}
"""

    prompt = f"""Write a clear, encouraging, and specific report for a job
candidate based on the fit analysis below. Structure it as:

1. Overall Fit Summary (1-2 sentences, honest and specific)
2. What's Working In Your Favor (bullet points, tied to real evidence)
3. Gaps To Close (bullet points, specific and actionable — not generic advice)
4. Suggested Next Steps (2-3 concrete actions, e.g. skills to learn, project
   ideas, resume changes)

Keep it direct and useful, not generic motivational filler. Every claim must
be traceable to the fit analysis provided.
{revision_note}

FIT ANALYSIS:
{state['fit_analysis']}
"""
    response = llm.invoke(prompt)
    return {
        "draft_report": response.content,
        "refine_count": state.get("refine_count", 0) + (1 if revision_note else 0),
    }


def critique_node(state: AgentState) -> dict:
    """
    The validator. Reviews the draft report against a quality rubric and
    either approves it or sends back specific, actionable feedback.

    This node is what maps directly to "validate AI-generated outputs" —
    nothing reaches the user without passing through a check first.
    """
    llm = get_llm()
    prompt = f"""You are a strict quality reviewer for career-advice reports.
Review the DRAFT REPORT below against this rubric:

1. Every claim in the report must be supported by the FIT ANALYSIS — no
   invented skills, no invented gaps.
2. The "Gaps To Close" section must be specific and actionable, not vague
   phrases like "improve your skills."
3. The tone must be honest but constructive — not falsely flattering, not
   discouraging.
4. It must not contradict itself (e.g. calling something both a strength and
   a gap without explanation).

FIT ANALYSIS (source of truth):
{state['fit_analysis']}

DRAFT REPORT TO REVIEW:
{state['draft_report']}

If the draft fully passes the rubric, respond with EXACTLY: APPROVED
If it does not, respond with a short bullet list of the SPECIFIC issues to
fix. Do not rewrite the report yourself — just list what's wrong.
"""
    response = llm.invoke(prompt).content
    approved = response.strip().upper().startswith("APPROVED")

    return {
        "critique_feedback": response,
        "is_approved": approved,
    }


def finalize_node(state: AgentState) -> dict:
    """Once approved (or refine limit hit), lock in the final report."""
    return {"final_report": state["draft_report"]}


def route_after_critique(state: AgentState) -> str:
    """
    Conditional edge: decide whether to loop back to the writer or finish.

    This function is what LangGraph calls to pick the next node — it's the
    piece that turns the graph from a straight line into a real loop.
    """
    if state.get("is_approved"):
        return "finalize"
    if state.get("refine_count", 0) >= state.get("max_refines", 2):
        # Safety valve: stop looping even if never approved, so the app
        # can't hang forever on a stubborn draft.
        return "finalize"
    return "write"
