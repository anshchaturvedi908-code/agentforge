"""
agents/reporter.py — Analysis & Reporter Agent (Member 1)

Responsibilities:
1. Synthesize validated evidence from `state["claims"]` and `state["sources"]`.
2. Generate a structured, strictly cited Markdown report (`state["final_report"]`).
3. Enforce a code-level citation check so fabricated citation IDs never survive.
4. Deterministically append the Claim Verification Table and Sources section
   directly from `state.py` so URLs and PDF filenames are 100% tamper-proof.
"""

import re
from typing import Dict, List, Set
from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm import get_llm
from state import (
    AgentState,
    ClaimRecord,
    SourceRecord,
    create_initial_state,
)


def _extract_text(content) -> str:
    """Safely extracts plain text whether the LLM returns a string or content blocks."""
    if isinstance(content, str):
        return content.strip()
    if isinstance(content, list):
        parts = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict) and "text" in block:
                parts.append(str(block["text"]))
        return "\n".join(parts).strip()
    return str(content).strip()


def _sanitize_citations(markdown_text: str, valid_ids: Set[str]) -> str:
    """
    Code-level guardrail: finds citation tags like [S1] or [PDF1-P3] in the LLM draft
    and removes any tag that does not exist in `state["sources"]`.
    """
    pattern = re.compile(r"\[(S\d+|PDF\d+(?:-P\d+)?)\](?!\()")

    def _check_match(match: re.Match) -> str:
        cit_id = match.group(1)
        if cit_id in valid_ids:
            return match.group(0)
        print(f"[Reporter Guardrail] Stripped fabricated citation: [{cit_id}]")
        return "[citation removed]"

    return pattern.sub(_check_match, markdown_text)


def _build_verification_table(claims: List[ClaimRecord]) -> str:
    """Builds a deterministic Markdown Verification Table straight from `state["claims"]`."""
    if not claims:
        return "_No claims were verified in this run._"

    lines = [
        "| Status | Claim | Sources | Verification Notes |",
        "| :--- | :--- | :--- | :--- |",
    ]
    badge_map = {
        "Verified": "✅ Verified",
        "Conflicting": "⚠️ Conflicting",
        "Unverified": "❓ Unverified",
    }
    for c in claims:
        status_label = badge_map.get(c.get("status", "Unverified"), c.get("status", ""))
        # Escape pipe characters so they never break the Markdown table layout
        claim_txt = c.get("claim", "").replace("|", "\\|")
        notes_txt = c.get("notes", "").replace("|", "\\|")
        src_list = ", ".join(f"[{sid}]" for sid in c.get("source_ids", [])) or "None"
        lines.append(f"| {status_label} | {claim_txt} | {src_list} | {notes_txt} |")

    return "\n".join(lines)


def _build_sources_section(sources: List[SourceRecord]) -> str:
    """Builds a deterministic Sources & Provenance list straight from `state["sources"]`."""
    if not sources:
        return "_No external or uploaded sources were retrieved._"

    lines = []
    for src in sources:
        location = src.get("url_or_file", "Unknown")
        date = src.get("date", "Unknown")
        title = src.get("title", "Untitled Source")
        lines.append(f"- **[{src['id']}]** {title} — `{location}` *(Date: {date})*")
    return "\n".join(lines)


def _format_claims_for_prompt(claims: List[ClaimRecord]) -> str:
    """Formats tagged claims cleanly so the LLM sees every status and note."""
    if not claims:
        return "No claims available."
    return "\n".join(
        f"- [{c['status']}] {c['claim']} | Sources: {c.get('source_ids', [])} | Notes: {c.get('notes', '')}"
        for c in claims
    )


def _format_sources_for_prompt(sources: List[SourceRecord]) -> str:
    """Formats available source snippets for the LLM synthesis pass."""
    if not sources:
        return "No sources available."
    return "\n".join(
        f"[{s['id']}] {s['title']} ({s.get('date', 'Unknown')}): {s['snippet']}"
        for s in sources
    )


def reporter_node(state: AgentState) -> Dict[str, str]:
    """
    LangGraph node function for the Analysis & Reporter Agent.
    Reads `topic`, `sources`, `claims`, and `iteration_count`,
    and returns ONLY the updated `final_report` string.
    """
    topic = state["topic"]
    sources = state.get("sources", [])
    claims = state.get("claims", [])
    iterations = state.get("iteration_count", 0)
    valid_ids = {src["id"] for src in sources}

    # --- Envelope 1: Fixed Rulebook (SystemMessage) ---
    system_msg = SystemMessage(
        content=(
            "You are the Analysis and Reporter Agent for AgentForge, a verified research system.\n"
            "Write a clear, concise, decision-ready Markdown research brief using ONLY the "
            "tagged claims and sources provided.\n\n"
            "Required Sections (use exact Markdown headings):\n"
            "## Executive Summary\n"
            "## Key Verified Findings\n"
            "## Conflicting Evidence & Open Gaps\n\n"
            "Strict Guardrails:\n"
            "- Cite sources inline using exact bracketed IDs like [S1] or [S2].\n"
            "- NEVER fabricate citations, invent URLs, or add facts from outside memory.\n"
            "- NEVER merge conflicting numbers into a fake consensus; state both sides clearly.\n"
            "- Clearly label any 'Unverified' point as unconfirmed.\n"
            "- Do NOT generate a References list or Verification Table at the bottom "
            "(those will be attached automatically by code)."
        )
    )

    # --- Envelope 2: Fresh Case File (HumanMessage) ---
    human_msg = HumanMessage(
        content=(
            f"Research Topic: {topic}\n"
            f"Re-Research Loops Completed: {iterations}\n\n"
            f"Verified & Tagged Claims:\n{_format_claims_for_prompt(claims)}\n\n"
            f"Allowed Sources:\n{_format_sources_for_prompt(sources)}\n\n"
            "Write the concise Markdown analysis following all guardrails above."
        )
    )

    # --- Call the LLM with graceful fallback ---
    try:
        llm = get_llm()
        response = llm.invoke([system_msg, human_msg])
        body_markdown = _extract_text(response.content)
        body_markdown = _sanitize_citations(body_markdown, valid_ids)
    except Exception as exc:
        print(f"[Reporter Fallback Warning] LLM call failed ({exc}). Using structured fallback.")
        body_markdown = (
            "## Executive Summary\n"
            f"Automated narrative synthesis encountered an API error (`{exc}`). "
            "Review the deterministic verification table and source provenance below."
        )

    # --- Assemble Final Report with Deterministic Tables & Provenance ---
    header = (
        f"# AgentForge Research Brief: {topic}\n"
        f"*Verification Loops Run: {iterations} | Sources Analyzed: {len(sources)} | "
        f"Claims Checked: {len(claims)}*"
    )
    verification_table = _build_verification_table(claims)
    sources_section = _build_sources_section(sources)

    full_report = (
        f"{header}\n\n"
        f"{body_markdown}\n\n"
        f"## Claim Verification Table\n\n"
        f"{verification_table}\n\n"
        f"## Sources & Provenance\n\n"
        f"{sources_section}\n"
    )

    return {"final_report": full_report}


# --- Independent Solo Self-Test (`python3 -m agents.reporter`) ---
if __name__ == "__main__":
    mock_sources: List[SourceRecord] = [
        {
            "id": "S1",
            "title": "India Renewable Cost Tracker 2025",
            "url_or_file": "https://example.com/india-lcoe-2025",
            "snippet": "Utility-scale solar LCOE in India averaged INR 2.60/kWh in 2025, cheaper than onshore wind at INR 3.30/kWh.",
            "date": "2025-09-10",
        },
        {
            "id": "S2",
            "title": "Energy Analytics Quarterly Brief",
            "url_or_file": "https://example.com/energy-brief-q3",
            "snippet": "Solar remains the lowest-cost power source in India (~INR 2.6/kWh). Cumulative installed solar capacity reached 98 GW by Q3 2025.",
            "date": "2025-10-02",
        },
        {
            "id": "S3",
            "title": "Uploaded_MNRE_Summary.pdf (Page 4)",
            "url_or_file": "Uploaded_MNRE_Summary.pdf",
            "snippet": "By Q3 2025, India's total installed solar power capacity crossed 105 GW following record utility additions.",
            "date": "2025-10-15",
        },
        {
            "id": "S4",
            "title": "Green Tech Forum Discussion",
            "url_or_file": "https://example.com/offshore-wind-rumor",
            "snippet": "Some industry observers speculate offshore wind tenders might halve costs by 2027, though no official auction data exists yet.",
            "date": "2025-11-01",
        },
    ]

    mock_claims: List[ClaimRecord] = [
        {
            "claim": "Utility-scale solar LCOE in India averaged INR 2.60/kWh in 2025.",
            "status": "Verified",
            "source_ids": ["S1", "S2"],
            "notes": "Both S1 and S2 confirm solar LCOE is approximately INR 2.60/kWh.",
        },
        {
            "claim": "Onshore wind LCOE averaged INR 3.30/kWh in 2025, making solar cheaper than wind.",
            "status": "Verified",
            "source_ids": ["S1"],
            "notes": "Directly supported by S1 without contradiction.",
        },
        {
            "claim": "Cumulative installed solar capacity reached 98 GW by Q3 2025.",
            "status": "Conflicting",
            "source_ids": ["S2", "S3"],
            "notes": "S2 states capacity reached 98 GW, whereas S3 states capacity crossed 105 GW by Q3 2025.",
        },
        {
            "claim": "Offshore wind tenders might halve costs by 2027.",
            "status": "Unverified",
            "source_ids": ["S4"],
            "notes": "Mentioned as speculation with no official auction data yet.",
        },
    ]

    test_state = create_initial_state(
        topic="Compare solar vs wind energy adoption and costs in India (2024-2026)",
        initial_sources=mock_sources,
    )
    test_state["claims"] = mock_claims
    test_state["iteration_count"] = 1

    print("=== Running Analysis & Reporter Agent ===\n")
    output = reporter_node(test_state)
    print(output["final_report"])