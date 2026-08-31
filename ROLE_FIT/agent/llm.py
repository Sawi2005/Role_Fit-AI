"""
LLM provider setup.

Uses Groq's free tier (fast inference on open models like Llama 3.3).
Kept in its own file so swapping providers later means changing one place,
not hunting through every node.
"""

import os
from langchain_groq import ChatGroq


def get_llm(temperature: float = 0.3):
    """
    Returns a configured Groq chat model.

    temperature is kept low (0.3) because this app does structured analysis,
    not creative writing — we want consistent, grounded output rather than
    varied/creative phrasing.
    """
    api_key = os.environ.get("GROQ_API_KEY")
    if not api_key:
        raise RuntimeError(
            "GROQ_API_KEY not found. Set it as an environment variable or in a "
            ".env file. Get a free key at https://console.groq.com"
        )

    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=temperature,
        groq_api_key=api_key,
    )
