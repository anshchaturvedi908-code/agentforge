"""
state.py — Shared State Contract for AgentForge (Co-owned by Member 1 & Member 2)

Every agent (Member 1) and every tool/UI screen (Member 2) reads from and writes to
the exact keys defined here so both halves connect cleanly without KeyError bugs.
"""

from typing import List, Literal, Optional, TypedDict

# Hard loop guardrail: prevents infinite agent retries (matches Slide 5 & Slide 7)
MAX_ITERATIONS = 2

# Allowed honesty tags for every verified claim (never guess!)
ClaimStatus = Literal["Verified", "Conflicting", "Unverified"]


class SourceRecord(TypedDict):
    """Blueprint for ONE retrieved piece of evidence (from Tavily web search or a PDF page)."""
    id: str            # Short unique citation tag, e.g., "S1", "S2", "PDF1-P3"
    title: str         # Webpage title or PDF filename + page number
    url_or_file: str   # Exact web URL or uploaded PDF filename
    snippet: str       # Extracted text snippet used as evidence
    date: str          # Publication date or "Unknown" if unavailable


class ClaimRecord(TypedDict):
    """Blueprint for ONE factual claim checked by the Verification Agent."""
    claim: str                 # The statement being evaluated
    status: ClaimStatus        # Must be "Verified", "Conflicting", or "Unverified"
    source_ids: List[str]      # Exact SourceRecord IDs backing (or clashing on) this claim
    notes: str                 # Short explanation of why it got this status


class AgentState(TypedDict):
    """
    The master shared whiteboard passed through LangGraph.
    Every node receives this dictionary and returns only the keys it updated.
    """
    topic: str                       # User's original research question
    sub_questions: List[str]         # Searchable sub-questions created by Planner Agent
    sources: List[SourceRecord]      # Evidence gathered from Tavily web search & PyMuPDF
    claims: List[ClaimRecord]        # Claims tagged Verified / Conflicting / Unverified
    iteration_count: int             # Tracks re-search loops (must stay <= MAX_ITERATIONS)
    final_report: str                # Final strictly cited Markdown report


def create_initial_state(
    topic: str,
    initial_sources: Optional[List[SourceRecord]] = None,
) -> AgentState:
    """
    Helper function to start a fresh research run with safe default values.
    Member 1 uses this for solo agent testing; Member 2 uses this inside app.py.
    """
    return {
        "topic": topic.strip(),
        "sub_questions": [],
        "sources": initial_sources if initial_sources is not None else [],
        "claims": [],
        "iteration_count": 0,
        "final_report": "",
    }


# --- Quick Self-Test (runs ONLY when you execute `python state.py` directly) ---
if __name__ == "__main__":
    sample_source: SourceRecord = {
        "id": "S1",
        "title": "Sample Energy Report",
        "url_or_file": "https://example.com/energy-2026",
        "snippet": "Solar capacity grew 22% year-over-year.",
        "date": "2026-01-15",
    }
    test_state = create_initial_state(
        topic="Compare solar vs wind adoption in India",
        initial_sources=[sample_source],
    )
    print("state.py contract OK!")
    print("Keys:", list(test_state.keys()))
    print("Loaded sources:", len(test_state["sources"]), "| Max loops:", MAX_ITERATIONS)