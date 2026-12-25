"""
agents/graph.py — LangGraph Orchestrator for AgentForge (Member 1)

Connects all agents into an iterative, self-correcting research graph:
  START -> planner -> retrieve -> verifier --(conflict & loops < 2)--> prepare_replan -> planner
                                           --(verified or loops == 2)--> reporter -> END

Design highlight:
- `search_fn` acts as a plug-in "USB port" so Member 1 can test the full loop
  solo with mock evidence today, and plug in Member 2's real `tools/web_search.py`
  during Phase 4 integration without rewriting a single line of agent logic.
"""

from typing import Callable, Dict, List, Literal, Optional
from langgraph.graph import END, START, StateGraph

from agents.planner import planner_node
from agents.reporter import reporter_node
from agents.verifier import has_unresolved_issues, verifier_node
from state import (
    AgentState,
    MAX_ITERATIONS,
    SourceRecord,
    create_initial_state,
)

# Type blueprint for any search function plugged into the graph:
# Takes (sub_questions, current_iteration, existing_sources) -> returns new SourceRecords
SearchFn = Callable[[List[str], int, List[SourceRecord]], List[SourceRecord]]


def _default_noop_search(
    sub_questions: List[str],
    iteration: int,
    existing_sources: List[SourceRecord],
) -> List[SourceRecord]:
    """Safe fallback if no web-search tool is plugged in (uses uploaded PDFs/sources only)."""
    return []


def _make_retrieve_node(search_fn: SearchFn):
    """
    Factory that wraps a search tool into a LangGraph node (`retrieve_node`)
    with try/except error recovery and automatic source deduplication.
    """
    def retrieve_node(state: AgentState) -> Dict[str, List[SourceRecord]]:
        sub_questions = state.get("sub_questions", [])
        iteration = state.get("iteration_count", 0)
        existing_sources = list(state.get("sources", []))

        # Keep track of already-collected source IDs & URLs so loops never duplicate evidence
        seen_ids = {s["id"] for s in existing_sources}
        seen_locations = {
            (s.get("url_or_file", ""), s.get("title", "")) for s in existing_sources
        }

        try:
            new_sources = search_fn(sub_questions, iteration, existing_sources) or []
            for src in new_sources:
                loc_key = (src.get("url_or_file", ""), src.get("title", ""))
                if src["id"] not in seen_ids and loc_key not in seen_locations:
                    existing_sources.append(src)
                    seen_ids.add(src["id"])
                    seen_locations.add(loc_key)
        except Exception as exc:
            # Graceful fallback (Slide 7): log failure and keep existing sources intact
            print(f"[Retrieve Fallback Warning] Search failed on loop {iteration}: {exc}")

        return {"sources": existing_sources}

    return retrieve_node


def prepare_replan_node(state: AgentState) -> Dict[str, int]:
    """
    Increments `iteration_count` before looping back to the Planner Agent.
    Because `iteration_count` becomes > 0, `planner_node` automatically switches
    into targeted Re-Plan mode to resolve flagged conflicts or gaps.
    """
    next_iteration = state.get("iteration_count", 0) + 1
    print(f"[Orchestrator] Unresolved claims detected -> starting Re-Plan Loop #{next_iteration}/{MAX_ITERATIONS}")
    return {"iteration_count": next_iteration}


def route_after_verifier(state: AgentState) -> Literal["replan", "report"]:
    """
    Conditional edge switch right after the Verification Agent.
    - Returns 'replan' if conflicts/unverified claims exist AND iteration_count < MAX_ITERATIONS.
    - Returns 'report' once verified OR when the hard max-2 loop ceiling is reached.
    """
    if has_unresolved_issues(state):
        return "replan"
    return "report"


def build_graph(
    search_fn: Optional[SearchFn] = None,
    start_from: Literal["planner", "retrieve"] = "planner",
):
    """
    Builds and compiles the AgentForge LangGraph StateGraph.

    Parameters:
    - search_fn: Optional retrieval function (plug Member 2's Tavily wrapper here in Phase 4).
    - start_from:
        - "planner"  -> full end-to-end run from raw topic.
        - "retrieve" -> starts right after HITL #1 (when Streamlit user already approved `sub_questions`).
    """
    active_search = search_fn if search_fn is not None else _default_noop_search
    retrieve_node = _make_retrieve_node(active_search)

    # 1. Create the graph backed by our shared state.py contract
    workflow = StateGraph(AgentState)

    # 2. Register all agent stations (nodes)
    workflow.add_node("planner", planner_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("verifier", verifier_node)
    workflow.add_node("prepare_replan", prepare_replan_node)
    workflow.add_node("reporter", reporter_node)

    # 3. Connect the tracks (normal edges)
    workflow.add_edge(START, start_from)
    workflow.add_edge("planner", "retrieve")
    workflow.add_edge("retrieve", "verifier")

    # 4. Connect the smart decision switch (conditional edge)
    workflow.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {
            "replan": "prepare_replan",  # Loop back when conflicts/gaps remain (< 2 loops)
            "report": "reporter",        # Move forward when verified or loop limit reached
        },
    )

    # 5. Close the loop & finish at END
    workflow.add_edge("prepare_replan", "planner")
    workflow.add_edge("reporter", END)

    return workflow.compile()


# --- Independent Solo Self-Test (`python3 -m agents.graph`) ---
if __name__ == "__main__":
    def _mock_search(
        sub_questions: List[str],
        iteration: int,
        existing_sources: List[SourceRecord],
    ) -> List[SourceRecord]:
        """
        Simulates a real 2-pass investigation:
        - Pass 0: Returns conflicting capacity numbers (98 GW vs 105 GW) -> forces a loop!
        - Pass 1 (Re-Plan Loop): Returns an official MNRE reconciliation note -> resolves the clash!
        """
        if iteration == 0:
            return [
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
                    "snippet": "Cumulative installed solar capacity in India stood at 98 GW by Q3 2025.",
                    "date": "2025-10-02",
                },
                {
                    "id": "S3",
                    "title": "Uploaded_MNRE_Summary.pdf (Page 4)",
                    "url_or_file": "Uploaded_MNRE_Summary.pdf",
                    "snippet": "India's total solar power capacity crossed 105 GW by Q3 2025 following record additions.",
                    "date": "2025-10-15",
                },
            ]

        if iteration == 1:
            return [
                {
                    "id": "S4",
                    "title": "MNRE Official Reconciliation Bulletin (Nov 2025)",
                    "url_or_file": "https://mnre.gov.in/example-2025-audit",
                    "snippet": (
                        "Clarification on Q3 2025 solar totals: utility-scale grid-connected solar reached 98 GW, "
                        "while adding 7.2 GW of rooftop and off-grid solar brings total cumulative solar capacity to 105.2 GW."
                    ),
                    "date": "2025-11-05",
                }
            ]

        return []

    print("=== Running Full AgentForge LangGraph End-to-End (Solo Mock Test) ===\n")
    graph = build_graph(search_fn=_mock_search)
    initial_state = create_initial_state(
        topic="Compare solar vs wind energy costs and Q3 2025 solar capacity in India"
    )

    final_state: Dict = dict(initial_state)

    # Stream node-by-node so we can watch the Brain think & loop in real time!
    for event in graph.stream(initial_state):
        for node_name, node_output in event.items():
            final_state.update(node_output)
            print(f"--> Finished node: [{node_name}]")
            if node_name == "planner":
                print(f"    Sub-questions ({len(node_output['sub_questions'])}): {node_output['sub_questions']}")
            elif node_name == "retrieve":
                print(f"    Total sources in memory: {len(node_output['sources'])}")
            elif node_name == "verifier":
                statuses = [c["status"] for c in node_output["claims"]]
                print(f"    Claim tags: {statuses}")

    print("\n" + "=" * 70)
    print(final_state["final_report"])