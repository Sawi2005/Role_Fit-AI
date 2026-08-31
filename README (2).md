# RoleFit AI

## Overview

This project is a multi-agent AI pipeline that evaluates how well a resume fits a job description, using LangGraph, Groq, and Streamlit. The objective is to automate resume-to-JD fit analysis while validating the AI's own output before presenting it to the user.

The project demonstrates an end-to-end agentic AI workflow, from structured requirement extraction to a self-correcting review loop, built entirely on free, open-model infrastructure.

---

## Problem Statement

Most LLM-based tools generate a single response and stop, with no check on whether that response is accurate, grounded, or useful. This project addresses that gap by adding a dedicated validation step: a critic agent reviews every draft against a quality rubric before it reaches the user, and automatically triggers a rewrite if the draft falls short.

---

## Architecture

The system is built as a directed graph of five specialized agents, coordinated using LangGraph:

- Plan
- Research
- Analyze
- Write
- Critique (loops back to Write if revision is needed)
- Finalize

```
plan -> research -> analyze -> write -> critique
                                  ^          |
                                  |  needs_work
                                  +----------+
                                             |
                                 approved / max retries
                                             v
                                        finalize
```

The critique-to-write edge is a conditional edge, not a fixed step. This means the execution path is decided at runtime based on the actual quality of the output, which is what makes the system agentic rather than a linear chain.

---

## Agent Responsibilities

| Agent | Role |
|---|---|
| Plan | Lays out how fit will be evaluated before any analysis begins |
| Research | Extracts structured requirements from the JD and relevant highlights from the resume |
| Analyze | Compares the two and identifies strong matches, partial matches, and gaps |
| Write | Drafts a candidate-facing recommendation report |
| Critique | Reviews the draft against a rubric — evidence-grounded, specific, honest, non-contradictory — and either approves it or lists issues to fix |
| Finalize | Locks in the approved (or max-retry) report as the final output |

---

## Key Features

- Multi-agent coordination across five specialized roles
- Self-validation through a dedicated critic agent
- Bounded refinement loop with a configurable retry limit
- Supports both PDF upload and raw text paste for resume and job description input
- Full reasoning trail exposed in the UI — plan, extracted data, analysis, and critique verdict, not just the final report

---

## Project Structure

```
roleFit-ai/
├── agent/
│   ├── state.py         # shared state schema used across all agents
│   ├── llm.py            # Groq LLM configuration
│   ├── nodes.py            # agent logic and routing rules
│   ├── graph.py              # LangGraph pipeline definition
│   └── pdf_utils.py            # PDF text extraction
├── sample_data/
│   ├── sample_resume.txt
│   └── sample_jd.txt
├── app.py                          # Streamlit application
├── requirements.txt
├── .env.example
└── README.md
```

---

## Tech Stack

- LangGraph — multi-agent orchestration
- Groq (Llama 3.3 70B) — free, fast LLM inference
- Streamlit — web interface
- pypdf — PDF text extraction

---

## Setup Instructions

1. Clone the repository
```
git clone https://github.com/<your-username>/roleFit-ai.git
cd roleFit-ai
```

2. Install dependencies
```
pip install -r requirements.txt
```

3. Add your Groq API key
```
cp .env.example .env
```
Edit `.env` and paste your free API key from console.groq.com.

4. Run the application
```
streamlit run app.py
```

5. Test it using the sample resume and job description provided in `sample_data/`, or upload your own.

---

## Future Improvements

- Use a second LLM or provider for the critique step to reduce self-review bias
- Add a live web-research agent to pull current company or role information
- Add persistent session storage using LangGraph's checkpointer for multi-session refinement
