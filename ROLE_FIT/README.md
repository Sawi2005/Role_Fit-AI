# RoleFit AI

A multi-agent AI pipeline that evaluates how well a resume fits a job description — and validates its own output before showing it to the user, instead of trusting a single LLM pass.

Built with **LangGraph**, **Groq** (free, fast open-model inference), and **Streamlit**. Fully free stack — no paid APIs required.

## Overview

Most beginner LLM projects are a single prompt in, single response out. RoleFit AI is different: it's a **stateful, multi-agent pipeline** where specialized nodes hand off work to each other, and a dedicated **critic agent reviews the output against a quality rubric** before it's finalized. If the draft fails the check, it's automatically routed back for revision — up to a configurable number of retries.

This mirrors a real production AI-quality pattern: don't ship AI-generated output to a user without validating it first.

## Architecture

```
plan → research → analyze → write → critique
                               ▲          │
                               │ needs_work
                               └──────────┘
                                          │
                              approved / max retries
                                          ▼
                                     finalize
```

| Node | Responsibility |
|---|---|
| **Plan** | Lays out how to evaluate fit before any analysis begins |
| **Research** | Extracts structured requirements from the JD and relevant highlights from the resume |
| **Analyze** | Compares the two — strong matches, partial matches, and genuine gaps |
| **Write** | Drafts a candidate-facing recommendation report |
| **Critique** | Reviews the draft against a rubric (evidence-grounded, specific, honest, non-contradictory); approves it or returns issues to fix |
| **Finalize** | Locks in the approved (or max-retry) report as the final output |

The `critique → write` edge is a **conditional loop**, not a fixed sequence — this is what makes the system agentic rather than a linear chain: the execution path is decided at runtime based on the actual content being reviewed.

## Features

- **Multi-agent coordination** — five specialized roles, each with a narrow job, rather than one prompt doing everything
- **Self-validation** — a real quality gate that can and does send drafts back for revision
- **Bounded refinement loop** — a configurable retry cap prevents infinite loops
- **PDF or paste input** — upload a resume/JD as a PDF, or paste raw text; both feed the same pipeline
- **Observable reasoning** — the UI exposes every intermediate step (plan, extracted requirements, analysis, critique verdict), not just the final answer

## Project Structure

```
roleFit-ai/
├── agent/
│   ├── state.py       # shared state schema all nodes read/write
│   ├── llm.py          # Groq LLM configuration
│   ├── nodes.py         # node functions + routing logic
│   ├── graph.py           # wires nodes into the LangGraph StateGraph
│   └── pdf_utils.py         # extracts text from uploaded PDFs
├── sample_data/
│   ├── sample_resume.txt
│   └── sample_jd.txt
├── app.py                       # Streamlit front-end
├── requirements.txt
├── .env.example
└── README.md
```

## Setup

1. **Clone and install dependencies**
   ```bash
   git clone https://github.com/<your-username>/roleFit-ai.git
   cd roleFit-ai
   pip install -r requirements.txt
   ```

2. **Get a free Groq API key**
   Create one at [console.groq.com](https://console.groq.com) — no credit card required.

3. **Set your key**
   ```bash
   cp .env.example .env
   # then edit .env and paste your key
   ```
   Or paste it directly into the app's sidebar at runtime.

4. **Run the app**
   ```bash
   streamlit run app.py
   ```

5. **Try it**
   Use the files in `sample_data/`, or upload/paste your own resume and JD.

## Tech Stack

- [LangGraph](https://github.com/langchain-ai/langgraph) — agent orchestration
- [Groq](https://groq.com) — free, fast inference (Llama 3.3 70B)
- [Streamlit](https://streamlit.io) — front-end
- [pypdf](https://pypdf.readthedocs.io) — PDF text extraction

## Possible Extensions

- Use a second LLM/provider for the critic pass, reducing the chance the same model rubber-stamps its own mistakes
- Add a live web-research node (e.g. Tavily) to pull current company/role information
- Persist runs with LangGraph's checkpointer for multi-session refinement
