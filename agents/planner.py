"""
agents/planner.py — Planner Agent (Member 1)

Responsibilities:
1. Pass 1 (Initial Plan): Break `state["topic"]` into 3–4 searchable `sub_questions`.
2. Pass 2+ (Re-Plan Loop): Read `Conflicting` / `Unverified` claims and generate
   targeted follow-up queries to resolve contradictions or fill evidence gaps.
"""

from typing import Dict, List
from pydantic import BaseModel, Field
from langchain_core.messages import HumanMessage, SystemMessage

from agents.llm import get_llm
from state import AgentState, create_initial_state


class ResearchPlan(BaseModel):
    """Strict output form forcing the LLM to return a clean list of questions."""
    sub_questions: List[str] = Field(
        description="3 to 4 concise, specific, web-searchable research sub-questions."
    )


def planner_node(state: AgentState) -> Dict[str, List[str]]:
    """
    LangGraph node function for the Planner Agent.
    Reads `topic`, `claims`, and `iteration_count` from shared state,
    and returns ONLY the updated `sub_questions` key.
    """
    topic = state["topic"]
    iteration = state.get("iteration_count", 0)
    claims = state.get("claims", [])

    # Check if the Verifier flagged any conflicting or unverified claims in a prior loop
    unresolved_claims = [
        c for c in claims if c.get("status") in ("Conflicting", "Unverified")
    ]

    # --- Envelope 1: Fixed Rulebook (SystemMessage) ---
    system_msg = SystemMessage(
        content=(
            "You are the Planner Agent for AgentForge, a verified research system.\n"
            "Your job is to create 3 to 4 sharp, specific, neutral sub-questions that "
            "can be answered via web search or uploaded documents.\n"
            "Rules:\n"
            "- Keep each sub-question concise (under 18 words) and search-friendly.\n"
            "- Avoid vague questions; target facts, numbers, dates, or comparisons.\n"
            "- Never invent facts or answer the questions yourself."
        )
    )

    # --- Envelope 2: Fresh Case File (HumanMessage) ---
    if iteration > 0 and unresolved_claims:
        # RE-PLAN MODE: Focus searches specifically on resolving flagged gaps/conflicts
        flagged_summary = "\n".join(
            f"- [{c['status']}] {c['claim']} (Note: {c.get('notes', '')})"
            for c in unresolved_claims
        )
        human_msg = HumanMessage(
            content=(
                f"Main Research Topic: {topic}\n\n"
                f"We are on Re-Research Loop #{iteration}. The Verification Agent found "
                f"these unresolved claims:\n{flagged_summary}\n\n"
                "Generate 2 to 3 targeted follow-up sub-questions specifically designed "
                "to resolve these conflicts or find authoritative missing evidence."
            )
        )
    else:
        # INITIAL PLAN MODE: First pass from the user's raw topic
        human_msg = HumanMessage(
            content=(
                f"Main Research Topic: {topic}\n\n"
                "Break this topic into 3 to 4 distinct, searchable sub-questions "
                "that cover the key angles needed for a well-verified report."
            )
        )

    # --- Call the LLM with a try/except fallback so one API glitch never crashes the app ---
    try:
        llm = get_llm(temperature=0.0)
        structured_llm = llm.with_structured_output(ResearchPlan)
        result: ResearchPlan = structured_llm.invoke([system_msg, human_msg])

        # Clean up whitespace and cap at 4 questions so Tavily searches stay fast
        cleaned_questions = [q.strip() for q in result.sub_questions if q.strip()][:4]
        if not cleaned_questions:
            cleaned_questions = [topic]

        return {"sub_questions": cleaned_questions}

    except Exception as exc:
        print(f"[Planner Fallback Warning] LLM call failed ({exc}). Using safe fallback.")
        return {"sub_questions": [topic]}


# --- Independent Solo Self-Test (runs when you execute `python -m agents.planner`) ---
if __name__ == "__main__":
    print("=== TEST 1: Initial Plan (Pass 1) ===")
    state_pass_1 = create_initial_state(
        topic="Compare solar vs wind energy adoption and costs in India (2024-2026)"
    )
    out_1 = planner_node(state_pass_1)
    for i, q in enumerate(out_1["sub_questions"], start=1):
        print(f"  {i}. {q}")

    print("\n=== TEST 2: Re-Plan After a Conflict (Loop #1) ===")
    state_pass_2 = create_initial_state(
        topic="Compare solar vs wind energy adoption and costs in India (2024-2026)"
    )
    state_pass_2["iteration_count"] = 1
    state_pass_2["claims"] = [
        {
            "claim": "India's installed solar capacity exceeded 100 GW in 2025.",
            "status": "Conflicting",
            "source_ids": ["S1", "S2"],
            "notes": "S1 reports 98 GW while S2 reports 105 GW for the same quarter.",
        }
    ]
    out_2 = planner_node(state_pass_2)
    for i, q in enumerate(out_2["sub_questions"], start=1):
        print(f"  {i}. {q}")