"""
agents/llm.py — Shared LLM Connector for AgentForge (Member 1)

Gives every agent one clean function — get_llm() — that connects to Gemini
(or automatically falls back to Groq if only GROQ_API_KEY is set in .env).
"""

import os
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_groq import ChatGroq

# Reads your private keys from the root .env file into Python
load_dotenv()


def get_llm(temperature: float = 0.0):
    """
    Returns a LangChain chat model ready for .invoke() and .with_structured_output().
    Keeping this in one file means model upgrades only happen here.
    """
    google_key = os.getenv("GOOGLE_API_KEY", "").strip()
    groq_key = os.getenv("GROQ_API_KEY", "").strip()

    # Option 1: Primary LLM — Google Gemini (updated to active model)
    if google_key and "your_gemini_key" not in google_key:
        model_name = os.getenv("GEMINI_MODEL", "gemini-3.5-flash-lite").strip()
        # Newer Gemini models use fixed sampling defaults, so we omit temperature here
        return ChatGoogleGenerativeAI(model=model_name)

    # Option 2: Backup LLM — Groq (Llama 3.3)
    if groq_key and "your_groq_key" not in groq_key:
        return ChatGroq(
            model="llama-3.3-70b-versatile",
            temperature=temperature,
        )

    raise ValueError(
        "No valid API key found! Open your .env file and paste a real "
        "GOOGLE_API_KEY or GROQ_API_KEY."
    )