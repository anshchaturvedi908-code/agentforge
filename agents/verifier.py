"""
agents/verifier.py — Verification Agent (Member 1)

Responsibilities:
1. Read `state["topic"]` and all retrieved evidence in `state["sources"]`.
2. Extract key claims and tag each strictly as:
   - "Verified"    (backed by consistent evidence in provided sources)
   - "Conflicting" (two or more sources directly disagree on facts/numbers)
   - "Unverified"  (insufficient, vague, or single unconfirmed claim)
3. Enforce a code-level citation guardrail so no fabricated source IDs survive.
4. Provide `has_unresolved_issues(state)` for LangGraph's conditional loop edge.
"""

from typing import Dict, List
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm import get_llm
from state import (
    AgentState,
    ClaimRecord,
    ClaimStatus,
    MAX_ITERATIONS,
    SourceRecord,
    create_initial_state,
)


class VerifiedClaimItem(BaseModel):
    """Strict form for ONE verified claim returned by the LLM."""
    claim: str = Field(description="A clear, concise single factual statement.")
    status: ClaimStatus = Field(
        description="Must be exactly 'Verified', 'Conflicting', or 'Unverified'."
    )
    source_ids: List[str] = Field(
        description="List of exact source IDs (e.g. ['S1', 'S2']) that support or clash on this claim."
    )
    notes: str = Field(
        description="One-sentence explanation of why this status was assigned."
    )


class VerificationResult(BaseModel):
    """Strict container forcing the LLM to return a clean list of claims."""
    claims: List[VerifiedClaimItem] = Field(
        description="3 to 6 key factual claims extracted and cross-checked from the sources."
    )


def _format_sources_for_prompt(sources: List[SourceRecord]) -> str:
    """Turns the list of SourceRecord dicts into a clean, readable evidence dossier."""
    lines = []
    for src in sources:
        lines.append(
            f"[{src['id']}] Title: {src['title']} | Date: {src.get('date', 'Unknown')}\n"
            f"    Location: {src['url_or_file']}\n"
            f"    Snippet: {src['snippet']}"
        )
    return "\n\n".join(lines)


def verifier_node(state: AgentState) -> Dict[str, List[ClaimRecord]]:
    """
    LangGraph node function for the Verification Agent.
    Reads `topic` and `sources`, and returns ONLY the updated `claims` list.
    """
    topic = state["topic"]
    sources = state.get("sources", [])

    # Graceful fallback: if no sources were retrieved at all, stay honest and never guess
    if not sources:
        return {
            "claims": [
                {
                    "claim": f"No supporting sources were retrieved for '{topic}'.",
                    "status": "Unverified",
                    "source_ids": [],
                    "notes": "Retrieval returned zero sources; additional search is needed.",
                }
            ]
        }

    # Keep a set of real source IDs so our Python guardrail can block invented citations
    valid_source_ids = {src["id"] for src in sources}
    evidence_dossier = _format_sources_for_prompt(sources)

    # --- Envelope 1: Fixed Rulebook (SystemMessage) ---
    system_msg = SystemMessage(
        content=(
            "You are the Verification Agent for AgentForge, a strict fact-checking system.\n"
            "Analyze ONLY the provided evidence snippets and extract 3 to 6 key factual claims "
            "relevant to the research topic.\n\n"
            "Tagging Rules (follow strictly):\n"
            "- 'Verified': Clearly supported by the provided sources with NO contradiction.\n"
            "- 'Conflicting': Two or more provided sources disagree on numbers, dates, or conclusions. "
            "Include ALL clashing source IDs and state both numbers/views in `notes`.\n"
            "- 'Unverified': Mentioned without confirmation, speculative, or lacking hard evidence.\n\n"
            "Safety Rules:\n"
            "- ONLY use exact source IDs shown in square brackets like [S1], [S2].\n"
            "- NEVER invent source IDs or rely on outside memory."
        )
    )

    # --- Envelope 2: Fresh Evidence Dossier (HumanMessage) ---
    human_msg = HumanMessage(
        content=(
            f"Research Topic: {topic}\n\n"
            f"Retrieved Evidence:\n{evidence_dossier}\n\n"
            "Cross-check the evidence above and return the structured list of tagged claims."
        )
    )

    try:
        llm = get_llm()
        structured_llm = llm.with_structured_output(VerificationResult)
        result: VerificationResult = structured_llm.invoke([system_msg, human_msg])

        # --- CODE-LEVEL GUARDRAIL: Strip any hallucinated source IDs ---
        sanitized_claims: List[ClaimRecord] = []
        for item in result.claims:
            real_ids = [sid for sid in item.source_ids if sid in valid_source_ids]
            status: ClaimStatus = item.status
            notes = item.notes.strip()

            # Never allow a claim with zero real sources to be marked "Verified"
            if status == "Verified" and not real_ids:
                status = "Unverified"
                notes = f"{notes} (Auto-downgraded: no valid source ID matched.)"

            sanitized_claims.append(
                {
                    "claim": item.claim.strip(),
                    "status": status,
                    "source_ids": real_ids,
                    "notes": notes,
                }
            )

        return {"claims": sanitized_claims}

    except Exception as exc:
        print(f"[Verifier Fallback Warning] LLM call failed ({exc}).")
        return {
            "claims": [
                {
                    "claim": f"Verification could not be completed for '{topic}'.",
                    "status": "Unverified",
                    "source_ids": [],
                    "notes": f"Fallback triggered due to verifier error: {exc}",
                }
            ]
        }


def has_unresolved_issues(state: AgentState) -> bool:
    """
    Decision helper used by LangGraph's conditional edge (`agents/graph.py`).
    Returns True ONLY when:
      1. At least one claim is 'Conflicting' or 'Unverified', AND
      2. We have not hit the hard loop ceiling (`iteration_count < MAX_ITERATIONS`).
    """
    iteration = state.get("iteration_count", 0)
    if iteration >= MAX_ITERATIONS:
        return False

    claims = state.get("claims", [])
    return any(c.get("status") in ("Conflicting", "Unverified") for c in claims)


# --- Independent Solo Self-Test (`python3 -m agents.verifier`) ---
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

    test_state = create_initial_state(
        topic="Compare solar vs wind energy adoption and costs in India (2024-2026)",
        initial_sources=mock_sources,
    )

    print("=== Running Verification Agent on 4 Mock Sources ===")
    output = verifier_node(test_state)
    test_state["claims"] = output["claims"]

    for i, c in enumerate(test_state["claims"], start=1):
        print(f"\n{i}. [{c['status']}] {c['claim']}")
        print(f"   Sources: {c['source_ids']}")
        print(f"   Notes:   {c['notes']}")

    print(f"\nShould trigger Re-Plan loop? -> {has_unresolved_issues(test_state)}")