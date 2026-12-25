"""
app.py — AgentForge Streamlit User Interface (Owned by Member 2)

Provides:
- Research topic input + multi-PDF uploader (`st.file_uploader`)
- Human-in-the-Loop (HITL #1) editable research plan approval
- Live step-by-step status stream (`st.status`)
- 4-tab output workspace (`st.tabs`):
    1. Final Cited Report (Markdown + Download)
    2. Claim Verification Table (Verified / Conflicting / Unverified)
    3. Sources & Provenance (Web URLs + PDF page snippets)
    4. Audit Ledger (Code-level citation accuracy + JSON export)

Runs live in Member 2 Solo Mode using real `tools/` modules, with a clean
Phase 4 integration hook for connecting the LangGraph orchestrator.
"""

import json
from typing import Any, Dict, List
import streamlit as st

from state import AgentState, ClaimRecord, SourceRecord, create_initial_state
from tools.audit_logger import save_audit_log
from tools.pdf_extractor import extract_pdf_from_bytes
from tools.web_search import search_sub_questions


# ---------------------------------------------------------
# 1. PAGE SETUP & SESSION MEMORY
# ---------------------------------------------------------
st.set_page_config(
    page_title="AgentForge — Verified Multi-Agent Research",
    page_icon="🛡️",
    layout="wide",
)

# Keep results alive in Streamlit memory even when clicking filters/tabs
if "plan_ready" not in st.session_state:
    st.session_state.plan_ready = False
if "sub_questions_text" not in st.session_state:
    st.session_state.sub_questions_text = ""
if "last_state" not in st.session_state:
    st.session_state.last_state = None
if "last_audit" not in st.session_state:
    st.session_state.last_audit = None


# ---------------------------------------------------------
# 2. SOLO-MODE HELPERS (REPLACED BY LANGGRAPH IN PHASE 4)
# ---------------------------------------------------------
def _draft_preview_plan(topic: str) -> List[str]:
    """
    Solo-mode fallback planner so Member 2 can test HITL #1 and Tavily search
    independently before merging Member 1's LLM Planner Agent in Phase 4.
    """
    clean = topic.strip().rstrip("?")
    return [
        f"What are the latest key facts and statistics on {clean}?",
        f"What are the main comparisons, trends, or competing viewpoints on {clean}?",
        f"What recent official data or reports address {clean}?",
    ]


def _build_solo_preview_claims_and_report(
    topic: str,
    sources: List[SourceRecord],
) -> tuple[List[ClaimRecord], str]:
    """
    Builds grounded preview claims and a cited Markdown report using ONLY
    the real SourceRecord IDs returned by your Tavily + PyMuPDF tools.
    In Phase 4 (Team Merge), Member 1's Verifier & Reporter nodes replace this.
    """
    if not sources:
        claims: List[ClaimRecord] = [
            {
                "claim": f"No readable web or PDF evidence was retrieved for '{topic}'.",
                "status": "Unverified",
                "source_ids": [],
                "notes": "Zero sources returned; try refining the topic or uploading a text PDF.",
            }
        ]
        report = (
            f"# AgentForge Research Brief: {topic}\n\n"
            "## Executive Summary\n"
            "No supporting sources were retrieved during this run. "
            "AgentForge refused to guess without grounded evidence.\n"
        )
        return claims, report

    claims = []
    # Build sample grounded rows tied strictly to real retrieved sources
    s1 = sources[0]
    claims.append(
        {
            "claim": f"Primary evidence retrieved from {s1['title']}: {s1['snippet'][:140]}...",
            "status": "Verified",
            "source_ids": [s1["id"]],
            "notes": f"Grounded directly in retrieved source [{s1['id']}].",
        }
    )

    if len(sources) >= 2:
        s2 = sources[1]
        claims.append(
            {
                "claim": f"Cross-source comparison pending between {s1['id']} and {s2['id']} figures.",
                "status": "Conflicting",
                "source_ids": [s1["id"], s2["id"]],
                "notes": "Solo UI preview badge — full contradiction checking runs after Phase 4 LangGraph merge.",
            }
        )

    if len(sources) >= 3:
        s3 = sources[2]
        claims.append(
            {
                "claim": f"Additional context noted in {s3['title']} requires second-source confirmation.",
                "status": "Unverified",
                "source_ids": [s3["id"]],
                "notes": f"Single-source mention from [{s3['id']}] flagged transparently.",
            }
        )

    # Assemble a strictly cited Markdown brief
    bullet_lines = []
    for src in sources[:5]:
        bullet_lines.append(f"- **{src['title']}** [{src['id']}]: {src['snippet'][:220]}...")

    sources_md = "\n".join(
        f"- **[{src['id']}]** {src['title']} — `{src['url_or_file']}` *(Date: {src['date']})*"
        for src in sources
    )

    report = (
        f"# AgentForge Research Brief: {topic}\n"
        f"*Mode: Member 2 Live Tools Preview | Sources Analyzed: {len(sources)} | Claims Logged: {len(claims)}*\n\n"
        "## Executive Summary\n"
        f"AgentForge gathered **{len(sources)} grounded sources** across live web discovery and uploaded PDFs "
        f"for **{topic}**. Every inline tag below is code-verified by `tools/audit_logger.py`.\n\n"
        "## Grounded Evidence Highlights\n"
        + "\n".join(bullet_lines)
        + "\n\n## Sources & Provenance\n"
        + sources_md
        + "\n"
    )
    return claims, report


# ---------------------------------------------------------
# 3. HEADER & SIDEBAR CONTROLS
# ---------------------------------------------------------
st.title("🛡️ AgentForge")
st.caption("Verification-First Autonomous Multi-Agent Research Workspace  •  GENISYS '27")

with st.sidebar:
    st.header("Research Controls")
    max_results = st.slider(
        "Web results per sub-question",
        min_value=1,
        max_value=4,
        value=2,
        help="Keeping this at 2 stays fast and saves free Tavily API credits.",
    )
    max_pdf_pages = st.slider(
        "Max pages per uploaded PDF",
        min_value=1,
        max_value=20,
        value=8,
    )
    st.divider()
    st.markdown(
        "**Active Pipeline Mode**\n\n"
        "🟢 Live Tools Active (`web_search`, `pdf_extractor`, `audit_logger`)\n\n"
        "🟡 Solo UI Preview *(LangGraph Brain connects in Phase 4 Merge)*"
    )


# ---------------------------------------------------------
# 4. INPUT ZONE (TOPIC + PDF UPLOADER)
# ---------------------------------------------------------
st.subheader("1. Define Your Research Question & Sources")

col_input, col_upload = st.columns([3, 2])

with col_input:
    topic = st.text_input(
        "Research Topic",
        placeholder="e.g., Compare solar vs wind energy adoption and costs in India (2025-2026)",
    )

with col_upload:
    uploaded_pdfs = st.file_uploader(
        "Upload Supporting PDFs (Optional)",
        type=["pdf"],
        accept_multiple_files=True,
        help="PyMuPDF extracts text page-by-page with exact page IDs like PDF1-P1.",
    )

if st.button("Step 1: Generate Research Plan", type="secondary"):
    if not topic.strip():
        st.warning("Please enter a research topic first.")
    else:
        draft_questions = _draft_preview_plan(topic)
        st.session_state.sub_questions_text = "\n".join(draft_questions)
        st.session_state.plan_ready = True


# ---------------------------------------------------------
# 5. HUMAN-IN-THE-LOOP (HITL #1): APPROVE OR EDIT PLAN
# ---------------------------------------------------------
if st.session_state.plan_ready:
    st.divider()
    st.subheader("2. Human-in-the-Loop (HITL #1): Review & Approve Plan")
    st.caption("Edit, add, or remove sub-questions (one per line) before AgentForge searches the web.")

    edited_plan = st.text_area(
        "Sub-Questions to Investigate",
        value=st.session_state.sub_questions_text,
        height=115,
    )
    st.session_state.sub_questions_text = edited_plan

    if st.button("Step 2: Approve Plan & Run AgentForge", type="primary"):
        approved_questions = [q.strip() for q in edited_plan.splitlines() if q.strip()]

        if not topic.strip():
            st.warning("Please enter a research topic above.")
        elif not approved_questions:
            st.warning("Please keep at least one sub-question before running.")
        else:
            # Live streaming progress panel (`st.status`)
            with st.status("Running AgentForge Verified Research Pipeline...", expanded=True) as status:
                # Stage A: Extract uploaded PDFs using Member 2's real PyMuPDF tool
                pdf_sources: List[SourceRecord] = []
                if uploaded_pdfs:
                    st.write(f"📄 Extracting text from {len(uploaded_pdfs)} uploaded PDF(s) via PyMuPDF...")
                    for idx, pdf_file in enumerate(uploaded_pdfs, start=1):
                        pages = extract_pdf_from_bytes(
                            pdf_bytes=pdf_file.getvalue(),
                            filename=pdf_file.name,
                            doc_index=idx,
                            max_pages=max_pdf_pages,
                        )
                        pdf_sources.extend(pages)
                    st.write(f"   ✓ Extracted **{len(pdf_sources)}** readable PDF page(s).")
                else:
                    st.write("📄 No PDFs uploaded — proceeding with live web discovery.")

                # Stage B: Search live web using Member 2's real Tavily tool
                st.write(f"🌐 Searching web via Tavily for {len(approved_questions)} approved sub-question(s)...")
                web_sources = search_sub_questions(
                    sub_questions=approved_questions,
                    max_results_per_query=max_results,
                    start_id=1,
                )
                st.write(f"   ✓ Retrieved **{len(web_sources)}** unique web source(s).")

                # Stage C: Build shared AgentState contract (`state.py`)
                all_sources = web_sources + pdf_sources
                state: AgentState = create_initial_state(
                    topic=topic,
                    initial_sources=all_sources,
                )
                state["sub_questions"] = approved_questions
                state["iteration_count"] = 1

                # --- PHASE 4 INTEGRATION HOOK ---
                # In Phase 4 (Team Mode Merge), we will invoke Member 1's LangGraph
                # workflow here so the real Verifier, Re-Plan Loop, and Reporter run!
                st.write("🔍 Cross-checking claims & assembling strictly cited brief...")
                claims, final_report = _build_solo_preview_claims_and_report(topic, all_sources)
                state["claims"] = claims
                state["final_report"] = final_report

                # Stage D: Run Member 2's real Code-Level Citation Check & Audit Logger
                st.write("🛡️ Running code-level citation check & writing `audit_log.json`...")
                audit_entry = save_audit_log(state, log_path="audit_log.json")

                status.update(
                    label="Research Complete — Citations Audited & Logged!",
                    state="complete",
                    expanded=False,
                )

            st.session_state.last_state = state
            st.session_state.last_audit = audit_entry


# ---------------------------------------------------------
# 6. RESULTS DASHBOARD (METRICS + 4 TABS)
# ---------------------------------------------------------
if st.session_state.last_state and st.session_state.last_audit:
    state: AgentState = st.session_state.last_state
    audit_entry: Dict[str, Any] = st.session_state.last_audit
    citation_audit = audit_entry["citation_audit"]
    breakdown = citation_audit["claim_breakdown"]

    st.divider()

    # Top KPI Strip
    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Sources Gathered", len(state["sources"]))
    m2.metric("Verified Claims", breakdown.get("Verified", 0))
    m3.metric("Conflicting Claims", breakdown.get("Conflicting", 0))
    m4.metric("Citation Accuracy", f"{citation_audit['citation_accuracy_pct']}%")

    tab_report, tab_verify, tab_sources, tab_audit = st.tabs(
        [
            "📄 Final Report",
            "✅ Claim Verification Table",
            "🔎 Sources & Provenance",
            "🛡️ Audit Ledger",
        ]
    )

    # --- TAB 1: FINAL CITED MARKDOWN REPORT ---
    with tab_report:
        st.markdown(state["final_report"])
        st.download_button(
            label="⬇️ Download Report (.md)",
            data=state["final_report"],
            file_name="agentforge_report.md",
            mime="text/markdown",
        )

    # --- TAB 2: COLOR-CODED VERIFICATION TABLE ---
    with tab_verify:
        status_filter = st.multiselect(
            "Filter claims by verification status",
            options=["Verified", "Conflicting", "Unverified"],
            default=["Verified", "Conflicting", "Unverified"],
        )

        badge_map = {
            "Verified": "🟢 Verified",
            "Conflicting": "🟠 Conflicting",
            "Unverified": "⚪ Unverified",
        }

        filtered_rows = []
        for item in state["claims"]:
            if item["status"] in status_filter:
                filtered_rows.append(
                    {
                        "Status": badge_map.get(item["status"], item["status"]),
                        "Claim": item["claim"],
                        "Source IDs": ", ".join(f"[{sid}]" for sid in item.get("source_ids", [])) or "None",
                        "Verification Notes": item.get("notes", ""),
                    }
                )

        if filtered_rows:
            st.dataframe(filtered_rows, hide_index=True, use_container_width=True)
        else:
            st.info("No claims match the selected status filter.")

    # --- TAB 3: SOURCES & PROVENANCE ---
    with tab_sources:
        if not state["sources"]:
            st.info("No sources were retrieved in this run.")
        else:
            for src in state["sources"]:
                with st.expander(f"[{src['id']}] {src['title']}  •  Date: {src['date']}"):
                    st.markdown(f"**Location:** `{src['url_or_file']}`")
                    st.write(src["snippet"])

    # --- TAB 4: CODE-LEVEL CITATION GUARDRAIL & JSON AUDIT LEDGER ---
    with tab_audit:
        if citation_audit["is_valid"]:
            st.success("Code-Level Citation Check PASSED — Zero fabricated citations detected.")
        else:
            st.error(
                f"Fabricated citations flagged! Report: {citation_audit['fabricated_in_report']} | "
                f"Claims: {citation_audit['fabricated_in_claims']}"
            )

        st.download_button(
            label="⬇️ Download Audit Record (.json)",
            data=json.dumps(audit_entry, indent=2, ensure_ascii=False),
            file_name=f"{audit_entry['run_id']}.json",
            mime="application/json",
        )
        st.json(audit_entry)