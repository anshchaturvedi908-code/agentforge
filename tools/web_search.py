"""
tools/web_search.py — Tavily Web Search Wrapper (Owned by Member 2)

Fetches live web evidence via the Tavily API and packages every result into the
exact `SourceRecord` format defined in `state.py`. Wrapped in `try/except` so
network glitches or API limits never crash AgentForge.
"""

import os
from typing import List, Set
from dotenv import load_dotenv
from tavily import TavilyClient

# Import the exact shared contract from state.py
from state import SourceRecord

# Load secret API keys from your local .env file
load_dotenv()


def _clean_snippet(text: str, max_chars: int = 700) -> str:
    """
    Removes messy extra line breaks/spaces and trims very long snippets
    so the AI agents receive clean, readable evidence.
    """
    if not text:
        return ""
    cleaned = " ".join(text.split())
    if len(cleaned) > max_chars:
        return cleaned[: max_chars - 3].rstrip() + "..."
    return cleaned


def search_web(
    query: str,
    max_results: int = 3,
    start_id: int = 1,
) -> List[SourceRecord]:
    """
    Runs ONE web search query on Tavily and returns a list of SourceRecord dicts.

    Parameters:
        query (str): The search question (e.g., a sub-question from Planner Agent).
        max_results (int): How many web results to fetch (default 3 to stay fast & free).
        start_id (int): Starting number for source IDs (e.g., 1 -> "S1", "S2", "S3").

    Returns:
        List[SourceRecord]: Formatted web sources, or [] if the search fails safely.
    """
    # 1. Guard against empty queries
    if not query or not query.strip():
        print("[web_search] Warning: Received an empty query. Skipping search.")
        return []

    # 2. Read the Tavily API key from .env
    api_key = os.getenv("TAVILY_API_KEY")
    if not api_key:
        print("[web_search] Warning: TAVILY_API_KEY is missing in .env. Returning empty list.")
        return []

    # 3. Call Tavily safely inside try/except (Fallback Guardrail)
    try:
        client = TavilyClient(api_key=api_key)
        response = client.search(
            query=query.strip(),
            max_results=max_results,
            search_depth="basic",  # Uses 1 API credit per search (friendly to free tier!)
        )
    except Exception as error:
        # Never crash the pipeline — log the issue and return an empty fallback list
        print(f"[web_search] Fallback triggered for query '{query}': {error}")
        return []

    # 4. Convert Tavily's raw results into our exact SourceRecord blueprint
    raw_results = response.get("results", [])
    formatted_sources: List[SourceRecord] = []
    current_id = start_id

    for item in raw_results:
        url = (item.get("url") or "").strip()
        snippet = _clean_snippet(item.get("content") or "")

        # Skip broken results that have neither a URL nor useful text
        if not url and not snippet:
            continue

        record: SourceRecord = {
            "id": f"S{current_id}",
            "title": (item.get("title") or "Untitled Web Source").strip(),
            "url_or_file": url if url else "Unknown URL",
            "snippet": snippet if snippet else "No snippet extracted.",
            "date": (item.get("published_date") or "Unknown").strip(),
        }
        formatted_sources.append(record)
        current_id += 1

    return formatted_sources


def search_sub_questions(
    sub_questions: List[str],
    max_results_per_query: int = 3,
    start_id: int = 1,
) -> List[SourceRecord]:
    """
    Helper for AgentForge's Discovery step: searches a list of sub-questions,
    removes duplicate URLs, and assigns clean sequential IDs (S1, S2, S3...).
    """
    all_sources: List[SourceRecord] = []
    seen_urls: Set[str] = set()
    next_id = start_id

    for question in sub_questions:
        results = search_web(
            query=question,
            max_results=max_results_per_query,
            start_id=next_id,
        )
        for src in results:
            url = src["url_or_file"]
            # Avoid adding the exact same webpage twice across sub-questions
            if url != "Unknown URL" and url in seen_urls:
                continue
            seen_urls.add(url)
            src["id"] = f"S{next_id}"
            all_sources.append(src)
            next_id += 1

    return all_sources


# --- Quick Self-Test (runs ONLY when you test this file directly) ---
if __name__ == "__main__":
    print("--- Test 1: Live Tavily Search ---")
    test_query = "India solar power capacity growth 2025 2026"
    sources = search_web(test_query, max_results=2, start_id=1)

    print(f"Found {len(sources)} sources for: '{test_query}'\n")
    for s in sources:
        print(f"[{s['id']}] {s['title']}")
        print(f"     URL:     {s['url_or_file']}")
        print(f"     Date:    {s['date']}")
        print(f"     Snippet: {s['snippet'][:140]}...\n")

    print("--- Test 2: Empty Query Fallback Check ---")
    fallback_result = search_web("   ")
    print("Empty query returned:", fallback_result, "(Expected: [])")