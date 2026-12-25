"""
tools/audit_logger.py — Audit Ledger & Code-Level Citation Guardrail (Owned by Member 2)

Responsibilities:
1. Code-level citation check: verifies every citation tag in `final_report` and
   `claims` actually exists in `state["sources"]` (zero fabricated references).
2. Audit logging: saves a complete, inspectable JSON record of every research
   run (sources, tagged claims, loop count, and citation accuracy) to `audit_log.json`.
"""

import json
import os
import re
from datetime import datetime, timezone
from typing import Any, Dict, List

# Import the exact shared contract from state.py
from state import AgentState, ClaimRecord, SourceRecord, create_initial_state

# Matches citation tags produced by our tools, e.g. [S1], [S12], [PDF1-P1], [PDF2-P10]
CITATION_PATTERN = re.compile(r"\[(S\d+|PDF\d+(?:-P\d+)?)\]")


def validate_citations(
    final_report: str,
    sources: List[SourceRecord],
    claims: List[ClaimRecord],
) -> Dict[str, Any]:
    """
    Pure-Python citation bouncer: checks that EVERY citation ID used in the
    report or in the claims table actually exists in `sources`.

    Returns a clean audit summary dictionary ready for `audit_log.json` and `app.py`.
    """
    valid_ids = {src["id"] for src in sources if src.get("id")}

    # 1. Check every inline citation tag inside the Markdown report (e.g. [S1], [PDF1-P2])
    report_citations = CITATION_PATTERN.findall(final_report or "")
    unique_report_citations = sorted(set(report_citations))
    fabricated_in_report = sorted(
        cid for cid in unique_report_citations if cid not in valid_ids
    )

    # 2. Check every source_id referenced inside the Verification Table (`claims`)
    claim_source_ids: List[str] = []
    claim_breakdown = {"Verified": 0, "Conflicting": 0, "Unverified": 0}

    for item in claims or []:
        status = item.get("status", "Unverified")
        if status in claim_breakdown:
            claim_breakdown[status] += 1
        for sid in item.get("source_ids", []):
            claim_source_ids.append(sid)

    fabricated_in_claims = sorted(
        {sid for sid in claim_source_ids if sid not in valid_ids}
    )

    # 3. Compute citation accuracy percentage
    total_unique_cited = set(unique_report_citations) | set(claim_source_ids)
    total_fabricated = set(fabricated_in_report) | set(fabricated_in_claims)

    if total_unique_cited:
        valid_cited_count = len(total_unique_cited - total_fabricated)
        accuracy_pct = round((valid_cited_count / len(total_unique_cited)) * 100.0, 1)
    else:
        accuracy_pct = 100.0 if not sources else 0.0

    return {
        "is_valid": len(total_fabricated) == 0,
        "citation_accuracy_pct": accuracy_pct,
        "valid_source_ids": sorted(valid_ids),
        "cited_in_report": unique_report_citations,
        "fabricated_in_report": fabricated_in_report,
        "fabricated_in_claims": fabricated_in_claims,
        "claim_breakdown": claim_breakdown,
    }


def load_audit_log(log_path: str = "audit_log.json") -> List[Dict[str, Any]]:
    """
    Safely reads past research runs from `audit_log.json`.
    Returns an empty list [] if the file does not exist yet or is unreadable.
    """
    if not os.path.exists(log_path):
        return []
    try:
        with open(log_path, "r", encoding="utf-8") as f:
            data = json.load(f)
            return data if isinstance(data, list) else []
    except Exception as error:
        print(f"[audit_logger] Warning: Could not read '{log_path}' ({error}). Starting fresh.")
        return []


def save_audit_log(
    state: AgentState,
    log_path: str = "audit_log.json",
) -> Dict[str, Any]:
    """
    Runs the code-level citation check on the finished `AgentState` and appends
    a timestamped audit record to `audit_log.json`.

    Wrapped in try/except so file-permission issues never crash AgentForge.
    """
    now_utc = datetime.now(timezone.utc)
    sources = state.get("sources", [])
    claims = state.get("claims", [])
    final_report = state.get("final_report", "")

    citation_audit = validate_citations(
        final_report=final_report,
        sources=sources,
        claims=claims,
    )

    entry: Dict[str, Any] = {
        "run_id": f"RUN-{now_utc.strftime('%Y%m%d-%H%M%S')}",
        "timestamp_utc": now_utc.isoformat(),
        "topic": state.get("topic", ""),
        "sub_questions": state.get("sub_questions", []),
        "iteration_count": state.get("iteration_count", 0),
        "source_count": len(sources),
        "claim_count": len(claims),
        "citation_audit": citation_audit,
        "sources": sources,
        "claims": claims,
    }

    try:
        history = load_audit_log(log_path)
        history.append(entry)
        with open(log_path, "w", encoding="utf-8") as f:
            json.dump(history, f, indent=2, ensure_ascii=False)
        print(f"[audit_logger] Saved {entry['run_id']} to '{log_path}'.")
    except Exception as error:
        print(f"[audit_logger] Fallback triggered: could not save '{log_path}' ({error}).")

    return entry


# --- Built-In Self-Test (`python -m tools.audit_logger`) ---
if __name__ == "__main__":
    mock_sources: List[SourceRecord] = [
        {
            "id": "S1",
            "title": "India Solar Capacity Tracker",
            "url_or_file": "https://example.com/solar-2025",
            "snippet": "Utility-scale solar LCOE averaged INR 2.60/kWh in 2025.",
            "date": "2025-10-01",
        },
        {
            "id": "PDF1-P1",
            "title": "MNRE_Brief_2025.pdf (Page 1)",
            "url_or_file": "MNRE_Brief_2025.pdf — Page 1",
            "snippet": "Cumulative installed solar power crossed 105 GW in Q3 2025.",
            "date": "2025-10-15",
        },
    ]

    clean_claims: List[ClaimRecord] = [
        {
            "claim": "Utility-scale solar LCOE averaged INR 2.60/kWh in 2025.",
            "status": "Verified",
            "source_ids": ["S1"],
            "notes": "Confirmed by S1.",
        },
        {
            "claim": "Installed solar capacity crossed 105 GW in Q3 2025.",
            "status": "Verified",
            "source_ids": ["PDF1-P1"],
            "notes": "Confirmed on Page 1 of uploaded MNRE PDF.",
        },
    ]

    print("--- Test 1: Clean Report & Save to audit_log.json ---")
    clean_state = create_initial_state(
        topic="India solar capacity and LCOE 2025",
        initial_sources=mock_sources,
    )
    clean_state["sub_questions"] = ["What was solar LCOE in 2025?", "What was total solar GW?"]
    clean_state["claims"] = clean_claims
    clean_state["iteration_count"] = 1
    clean_state["final_report"] = (
        "Solar averaged INR 2.60/kWh [S1] and total capacity crossed 105 GW [PDF1-P1]."
    )

    saved_entry = save_audit_log(clean_state, log_path="audit_log.json")
    print("Audit Passed?:", saved_entry["citation_audit"]["is_valid"], "(Expected: True)")
    print("Citation Accuracy:", f"{saved_entry['citation_audit']['citation_accuracy_pct']}%")
    print("Claim Breakdown:", saved_entry["citation_audit"]["claim_breakdown"])

    print("\n--- Test 2: Catching Fabricated Citations (Guardrail Test) ---")
    bad_claims: List[ClaimRecord] = [
        {
            "claim": "Fake claim pointing to nonexistent PDF page.",
            "status": "Unverified",
            "source_ids": ["PDF9-P9"],
            "notes": "Testing hallucinated source ID.",
        }
    ]
    bad_audit = validate_citations(
        final_report="Valid fact [S1], plus a hallucinated reference [S99].",
        sources=mock_sources,
        claims=bad_claims,
    )
    print("Audit Passed?:", bad_audit["is_valid"], "(Expected: False)")
    print("Fabricated in Report:", bad_audit["fabricated_in_report"], "(Expected: ['S99'])")
    print("Fabricated in Claims:", bad_audit["fabricated_in_claims"], "(Expected: ['PDF9-P9'])")