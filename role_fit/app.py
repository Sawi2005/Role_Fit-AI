"""
JD-Fit Analyzer — Streamlit front-end.

Paste a resume and a job description, and a multi-agent LangGraph pipeline
(plan -> research -> analyze -> write -> critique -> refine) evaluates fit
and produces a validated recommendation report.

Run with:
    streamlit run app.py
"""

import os
import streamlit as st
from dotenv import load_dotenv

load_dotenv()

from agent.graph import build_graph  # noqa: E402
from agent.pdf_utils import extract_text_from_pdf  # noqa: E402

st.set_page_config(
    page_title="JD-Fit Analyzer",
    page_icon="🧭",
    layout="wide",
)

# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
with st.sidebar:
    st.title("🧭 JD-Fit Analyzer")
    st.markdown(
        "A multi-agent pipeline that checks how well a resume fits a job "
        "description — and validates its own output before showing it to you."
    )
    st.markdown("---")
    st.markdown("### How it works")
    st.markdown(
        """
1. **Plan** — lays out how to evaluate fit
2. **Research** — extracts JD requirements + resume highlights
3. **Analyze** — finds matches, partial matches, and gaps
4. **Write** — drafts a recommendation report
5. **Critique** — checks the draft against a quality rubric
6. **Refine** — rewrites automatically if it fails the check
"""
    )
    st.markdown("---")

    api_key_input = st.text_input(
        "Groq API Key",
        type="password",
        value=os.environ.get("GROQ_API_KEY", ""),
        help="Free key from https://console.groq.com — no credit card required.",
    )
    if api_key_input:
        os.environ["GROQ_API_KEY"] = api_key_input

    max_refines = st.slider(
        "Max refinement loops",
        min_value=0,
        max_value=3,
        value=2,
        help="How many times the writer is allowed to redo the report if the critic rejects it.",
    )

    st.markdown("---")
    st.caption("Built with LangGraph + Groq (Llama 3.3) + Streamlit — 100% free stack.")

# ---------------------------------------------------------------------------
# Main input area
# ---------------------------------------------------------------------------
st.header("Provide your resume and the job description")


def get_text_input(label: str, key_prefix: str, default_placeholder: str) -> str:
    """
    Renders a small toggle (Upload PDF / Paste text) for one input field and
    returns the resulting text, however the person chose to provide it.

    Keeping this as one function avoids repeating the same upload/paste
    logic twice (once for resume, once for JD).
    """
    mode = st.radio(
        f"{label} — input method",
        options=["Upload PDF", "Paste text"],
        horizontal=True,
        key=f"{key_prefix}_mode",
    )

    if mode == "Upload PDF":
        uploaded_file = st.file_uploader(
            f"Upload {label} (PDF)",
            type=["pdf"],
            key=f"{key_prefix}_pdf",
        )
        if uploaded_file is None:
            return ""
        try:
            extracted = extract_text_from_pdf(uploaded_file)
        except RuntimeError as e:
            st.error(str(e))
            return ""

        if not extracted:
            st.warning(
                f"No selectable text found in this PDF. If it's a scanned "
                f"image, try 'Paste text' instead."
            )
            return ""

        with st.expander(f"Preview extracted {label.lower()} text"):
            st.text(extracted[:2000] + ("..." if len(extracted) > 2000 else ""))
        return extracted

    # mode == "Paste text"
    return st.text_area(
        f"{label} text",
        height=280,
        placeholder=default_placeholder,
        key=f"{key_prefix}_text",
    )


col1, col2 = st.columns(2)
with col1:
    resume_text = get_text_input(
        "Resume", "resume", "Paste your resume text here..."
    )
with col2:
    jd_text = get_text_input(
        "Job Description", "jd", "Paste the job description here..."
    )

run_button = st.button("Analyze Fit", type="primary", use_container_width=True)

# ---------------------------------------------------------------------------
# Run the agent pipeline
# ---------------------------------------------------------------------------
if run_button:
    if not os.environ.get("GROQ_API_KEY"):
        st.error("Please enter a Groq API key in the sidebar first.")
    elif not resume_text.strip() or not jd_text.strip():
        st.error("Please paste both a resume and a job description.")
    else:
        graph = build_graph()

        initial_state = {
            "resume_text": resume_text,
            "jd_text": jd_text,
            "plan": "",
            "jd_requirements": "",
            "resume_highlights": "",
            "fit_analysis": "",
            "draft_report": "",
            "critique_feedback": "",
            "is_approved": False,
            "refine_count": 0,
            "max_refines": max_refines,
            "final_report": "",
        }

        status_placeholder = st.empty()
        result_state = None

        with st.spinner("Running the agent pipeline..."):
            # .stream() lets us show live progress as each node finishes,
            # instead of a single opaque "loading" spinner.
            for step_output in graph.stream(initial_state):
                node_name = list(step_output.keys())[0]
                status_placeholder.info(f"Running node: **{node_name}**")
                result_state = step_output[node_name]
                # merge into a running full-state view for display later
                initial_state.update(step_output[node_name])

        status_placeholder.success("Pipeline complete.")

        final_state = initial_state

        st.markdown("---")
        st.header("📋 Final Report")
        st.markdown(final_state.get("final_report") or final_state.get("draft_report", ""))

        refine_count = final_state.get("refine_count", 0)
        if refine_count > 0:
            st.info(
                f"🔁 The critic sent this report back for revision **{refine_count} time(s)** "
                f"before approving it."
            )
        else:
            st.info("✅ The critic approved the report on the first pass — no revisions needed.")

        with st.expander("🔍 See the agent's full reasoning trail (plan, research, analysis, critique)"):
            st.subheader("1. Plan")
            st.markdown(final_state.get("plan", ""))

            st.subheader("2. Extracted JD Requirements")
            st.markdown(final_state.get("jd_requirements", ""))

            st.subheader("3. Extracted Resume Highlights")
            st.markdown(final_state.get("resume_highlights", ""))

            st.subheader("4. Fit Analysis")
            st.markdown(final_state.get("fit_analysis", ""))

            st.subheader("5. Critic's Final Verdict")
            st.markdown(final_state.get("critique_feedback", ""))
