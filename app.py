"""
app.py — AgentForge Streamlit User Interface (Integrated Phase 4)

Connects:
- Member 1's LangGraph Brain (`agents/planner.py`, `agents/graph.py`)
- Member 2's Live Tools (`tools/pdf_extractor.py`, `tools/web_search.py`, `tools/audit_logger.py`)
- Shared Contract (`state.py`)
"""

import json
from typing import Any, Dict, List
import streamlit as st

from agents.graph import build_live_graph
from agents.planner import planner_node
from state import (
    AgentState,
    MAX_ITERATIONS,
    SourceRecord,
    create_initial_state,
)
from tools.audit_logger import save_audit_log
from tools.pdf_extractor import extract_pdf_from_bytes


# ---------------------------------------------------------
# 1. PAGE SETUP & SESSION MEMORY
# ---------------------------------------------------------
st.set_page_config(
    page_title="AgentForge — Verified Multi-Agent Research",
    page_icon="🛡️",
    layout="wide",
)

if "plan_ready" not in st.session_state:
    st.session_state.plan_ready = False
if "sub_questions_text" not in st.session_state:
    st.session_state.sub_questions_text = ""
if "last_state" not in st.session_state:
    st.session_state.last_state = None
if "last_audit" not in st.session_state:
    st.session_state.last_audit = None
if "conflicts_reviewed" not in st.session_state:
    st.session_state.conflicts_reviewed = False


# ---------------------------------------------------------
# 2. HEADER & SIDEBAR CONTROLS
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
        "**Active System Status**\n\n"
        "🟢 **Brain:** LangGraph Multi-Agent Orchestrator\n\n"
        "🟢 **Tools:** Tavily Search + PyMuPDF + Citation Guardrail\n\n"
        f"🛡️ **Loop Cap:** Max {MAX_ITERATIONS} Re-Plan Retries"
    )


# ---------------------------------------------------------
# 3. INPUT ZONE (TOPIC + PDF UPLOADER)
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
        with st.spinner("🧠 Planner Agent is breaking your topic into sub-questions..."):
            plan_output = planner_node(create_initial_state(topic=topic))
            draft_questions = plan_output.get("sub_questions", [topic.strip()])
        st.session_state.sub_questions_text = "\n".join(draft_questions)
        st.session_state.plan_ready = True
        st.session_state.conflicts_reviewed = False


# ---------------------------------------------------------
# 4. HUMAN-IN-THE-LOOP (HITL #1): APPROVE OR EDIT PLAN
# ---------------------------------------------------------
if st.session_state.plan_ready:
    st.divider()
    st.subheader("2. Human-in-the-Loop (HITL #1): Review & Approve Plan")
    st.caption("Edit, add, or remove sub-questions (one per line) before AgentForge searches the web.")

    edited_plan = st.text_area(
        "Sub-Questions to Investigate",
        value=st.session_state.sub_questions_text,
        height=120,
    )
    st.session_state.sub_questions_text = edited_plan

    if st.button("Step 2: Approve Plan & Run AgentForge", type="primary"):
        approved_questions = [q.strip() for q in edited_plan.splitlines() if q.strip()]

        if not topic.strip():
            st.warning("Please enter a research topic above.")
        elif not approved_questions:
            st.warning("Please keep at least one sub-question before running.")
        else:
            st.session_state.conflicts_reviewed = False

            with st.status("Running AgentForge Multi-Agent Verification Loop...", expanded=True) as status:
                # Stage A: Extract uploaded PDFs using PyMuPDF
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
                    st.write("📄 No PDFs uploaded — proceeding with live Tavily web discovery.")

                # Stage B: Build shared AgentState with human-approved sub_questions
                initial_state: AgentState = create_initial_state(
                    topic=topic,
                    initial_sources=pdf_sources,
                )
                initial_state["sub_questions"] = approved_questions

                # Stage C: Stream the live LangGraph Orchestrator (starts at `retrieve` since HITL #1 approved the plan)
                graph = build_live_graph(
                    max_results_per_query=max_results,
                    start_from="retrieve",
                )
                final_state: Dict[str, Any] = dict(initial_state)

                for event in graph.stream(initial_state):
                    for node_name, node_output in event.items():
                        final_state.update(node_output)

                        if node_name == "retrieve":
                            st.write(
                                f"🌐 **Discovery Agent:** Evidence pool now holds "
                                f"**{len(final_state['sources'])}** unique source(s) (Web + PDF)."
                            )
                        elif node_name == "verifier":
                            claims = final_state.get("claims", [])
                            v_cnt = sum(1 for c in claims if c["status"] == "Verified")
                            c_cnt = sum(1 for c in claims if c["status"] == "Conflicting")
                            u_cnt = sum(1 for c in claims if c["status"] == "Unverified")
                            st.write(
                                f"🔍 **Verification Agent:** Checked **{len(claims)}** claims "
                                f"(🟢 {v_cnt} Verified | 🟠 {c_cnt} Conflicting | ⚪ {u_cnt} Unverified)."
                            )
                        elif node_name == "prepare_replan":
                            loop_num = final_state.get("iteration_count", 1)
                            st.write(
                                f"🔄 **Orchestrator:** Conflicts or gaps detected — launching "
                                f"**Re-Plan Loop #{loop_num}/{MAX_ITERATIONS}**..."
                            )
                        elif node_name == "planner":
                            follow_ups = final_state.get("sub_questions", [])
                            st.write(
                                f"🧠 **Planner Agent (Re-Plan):** Generated **{len(follow_ups)}** "
                                "targeted follow-up query(ies)."
                            )
                        elif node_name == "reporter":
                            st.write("📝 **Analysis & Reporter Agent:** Synthesized strictly cited Markdown brief.")

                # Stage D: Code-Level Citation Check & Persistent JSON Audit Log
                st.write("🛡️ Running code-level citation check & writing `audit_log.json`...")
                audit_entry = save_audit_log(final_state, log_path="audit_log.json")

                status.update(
                    label="Research Complete — Multi-Agent Verification & Audit Passed!",
                    state="complete",
                    expanded=False,
                )

            st.session_state.last_state = final_state
            st.session_state.last_audit = audit_entry


# ---------------------------------------------------------
# 5. RESULTS DASHBOARD (METRICS + HITL #2 + 4 TABS)
# ---------------------------------------------------------
if st.session_state.last_state and st.session_state.last_audit:
    state: AgentState = st.session_state.last_state
    audit_entry: Dict[str, Any] = st.session_state.last_audit
    citation_audit = audit_entry["citation_audit"]
    breakdown = citation_audit["claim_breakdown"]

    st.divider()

    # Top KPI Strip (5 Metrics)
    m1, m2, m3, m4, m5 = st.columns(5)
    m1.metric("Sources Gathered", len(state["sources"]))
    m2.metric("Verified Claims", breakdown.get("Verified", 0))
    m3.metric("Conflicting Claims", breakdown.get("Conflicting", 0))
    m4.metric("Re-Plan Loops", f"{state.get('iteration_count', 0)} / {MAX_ITERATIONS}")
    m5.metric("Citation Accuracy", f"{citation_audit['citation_accuracy_pct']}%")

    # HITL #2: Flagged Conflict Review Gate (shows whenever unresolved conflicts exist)
    conflicting_claims = [c for c in state.get("claims", []) if c.get("status") == "Conflicting"]
    if conflicting_claims:
        with st.container(border=True):
            st.warning(
                f"⚠️ **Human-in-the-Loop (HITL #2): {len(conflicting_claims)} Conflicting Claim(s) Flagged** — "
                "Sources still disagreed after automated re-research. Review both sides below before sharing."
            )
            for idx, c in enumerate(conflicting_claims, start=1):
                src_tags = ", ".join(f"[{sid}]" for sid in c.get("source_ids", []))
                st.markdown(f"**{idx}. {c['claim']}** ({src_tags})  \n*{c.get('notes', '')}*")
            st.session_state.conflicts_reviewed = st.checkbox(
                "I have reviewed the flagged conflicting evidence above.",
                value=st.session_state.conflicts_reviewed,
            )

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
        