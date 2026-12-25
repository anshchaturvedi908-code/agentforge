"""
agents/graph.py — LangGraph Orchestrator for AgentForge (Integrated Phase 4)

Connects Member 1's agents (`planner`, `verifier`, `reporter`) with Member 2's
real Tavily discovery tool (`tools/web_search.py`):
  START -> planner -> retrieve -> verifier --(conflict & loops < 2)--> prepare_replan -> planner
                                           --(verified or loops == 2)--> reporter -> END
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
from tools.web_search import search_sub_questions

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


def _next_web_source_id(existing_sources: List[SourceRecord]) -> int:
    """
    Finds the highest existing 'S<number>' ID in shared state so Re-Plan loops
    always assign fresh IDs (e.g. S7, S8...) without overwriting Pass 0 sources.
    """
    max_num = 0
    for src in existing_sources:
        sid = src.get("id", "")
        if sid.startswith("S") and sid[1:].isdigit():
            max_num = max(max_num, int(sid[1:]))
    return max_num + 1


def make_tavily_search_fn(max_results_per_query: int = 2) -> SearchFn:
    """
    Phase 4 Adapter: plugs Member 2's `tools/web_search.py` cleanly into
    Member 1's LangGraph `retrieve` node.
    """
    def tavily_search_fn(
        sub_questions: List[str],
        iteration: int,
        existing_sources: List[SourceRecord],
    ) -> List[SourceRecord]:
        start_id = _next_web_source_id(existing_sources)
        return search_sub_questions(
            sub_questions=sub_questions,
            max_results_per_query=max_results_per_query,
            start_id=start_id,
        )

    return tavily_search_fn


def _make_retrieve_node(search_fn: SearchFn):
    """
    Factory that wraps a search tool into a LangGraph node (`retrieve_node`)
    with try/except error recovery and automatic source deduplication.
    """
    def retrieve_node(state: AgentState) -> Dict[str, List[SourceRecord]]:
        sub_questions = state.get("sub_questions", [])
        iteration = state.get("iteration_count", 0)
        existing_sources = list(state.get("sources", []))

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
            print(f"[Retrieve Fallback Warning] Search failed on loop {iteration}: {exc}")

        return {"sources": existing_sources}

    return retrieve_node


def prepare_replan_node(state: AgentState) -> Dict[str, int]:
    """Increments `iteration_count` before looping back to the Planner Agent."""
    next_iteration = state.get("iteration_count", 0) + 1
    print(f"[Orchestrator] Unresolved claims detected -> starting Re-Plan Loop #{next_iteration}/{MAX_ITERATIONS}")
    return {"iteration_count": next_iteration}


def route_after_verifier(state: AgentState) -> Literal["replan", "report"]:
    """Conditional edge switch right after the Verification Agent."""
    if has_unresolved_issues(state):
        return "replan"
    return "report"


def build_graph(
    search_fn: Optional[SearchFn] = None,
    start_from: Literal["planner", "retrieve"] = "planner",
):
    """Builds and compiles the AgentForge LangGraph StateGraph."""
    active_search = search_fn if search_fn is not None else _default_noop_search
    retrieve_node = _make_retrieve_node(active_search)

    workflow = StateGraph(AgentState)
    workflow.add_node("planner", planner_node)
    workflow.add_node("retrieve", retrieve_node)
    workflow.add_node("verifier", verifier_node)
    workflow.add_node("prepare_replan", prepare_replan_node)
    workflow.add_node("reporter", reporter_node)

    workflow.add_edge(START, start_from)
    workflow.add_edge("planner", "retrieve")
    workflow.add_edge("retrieve", "verifier")

    workflow.add_conditional_edges(
        "verifier",
        route_after_verifier,
        {
            "replan": "prepare_replan",
            "report": "reporter",
        },
    )

    workflow.add_edge("prepare_replan", "planner")
    workflow.add_edge("reporter", END)

    return workflow.compile()


def build_live_graph(
    max_results_per_query: int = 2,
    start_from: Literal["planner", "retrieve"] = "retrieve",
):
    """
    One-line entry point for Streamlit `app.py`: builds the full LangGraph
    orchestrator already wired to Member 2's live Tavily web search tool.
    """
    return build_graph(
        search_fn=make_tavily_search_fn(max_results_per_query=max_results_per_query),
        start_from=start_from,
    )


# --- Quick Live Terminal Test (`python3 -m agents.graph`) ---
if __name__ == "__main__":
    print("=== Testing Live Integrated Graph (Gemini + Tavily) ===")
    graph = build_live_graph(max_results_per_query=2, start_from="planner")
    initial_state = create_initial_state(
        topic="Compare solar vs wind energy costs in India in 2025"
    )

    final_state: Dict = dict(initial_state)
    for event in graph.stream(initial_state):
        for node_name, node_output in event.items():
            final_state.update(node_output)
            print(f"--> Finished node: [{node_name}]")

    print("\nSources collected:", len(final_state["sources"]))
    print("Claims verified:", len(final_state["claims"]))
    print("Re-Plan loops run:", final_state["iteration_count"])

    