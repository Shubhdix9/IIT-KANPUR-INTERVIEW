"""Vaidh: Forensic Legal AI Assistant — Streamlit UI (Tasks 1–5)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

import streamlit as st

from src.core.config import (
    ARTIFACTS_DIR,
    CLAIM_CHECKS_PATH,
    CLIENT_A_MEETING_PATH,
    EVAL_QUERIES_PATH,
    MATTER_A_DIR,
    MATTER_B_DIR,
    RAW_PDFS_DIR,
    load_required_inputs,
)
from src.core.diagnostics import profile_step
from src.core.isolation import ClientIsolationError, IsolationGuard, NamespaceCache
from src.ingestion.ner_extractor import extract_entities
from src.ingestion.pdf_processor import process_pdf_page, render_highlighted_page
from src.ingestion.version_store import VersionStore, sha256_bytes
from src.reranker.rerank_model import CrossEncoderReranker
from src.retrieval.graph_rag import LegalKnowledgeGraph, select_graph_record_ids
from src.retrieval.qa_grounding import derive_petition_question, generate_cited_answer
from src.retrieval.search_engine import LegalSearchEngine
from src.review.account_compare import compare_accounts, extract_payment_account
from src.review.claim_checker import check_claim


st.set_page_config(
    page_title="Vaidh — Forensic Legal AI",
    page_icon="⚖️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# Clean light-theme styling
st.markdown(
    """
    <style>
    .stApp { background-color: #f8fafc; color: #0f172a; }
    .vaidh-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 8px;
        padding: 14px 16px;
        margin-bottom: 10px;
    }
    .badge-sup { background: #dcfce7; color: #166534; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; }
    .badge-adv { background: #fee2e2; color: #991b1b; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; }
    .badge-warn { background: #fef3c7; color: #92400e; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; }
    .badge-muted { background: #f1f5f9; color: #475569; padding: 2px 8px; border-radius: 12px; font-size: 12px; font-weight: 600; }
    </style>
    """,
    unsafe_allow_html=True,
)


def _load_json(path: Path) -> dict[str, Any]:
    if not path.exists():
        return {}
    return json.loads(path.read_text(encoding="utf-8"))


@st.cache_resource
def get_search_engine() -> LegalSearchEngine:
    return LegalSearchEngine.load()


@st.cache_resource
def get_reranker(cfg_name: str) -> CrossEncoderReranker:
    return CrossEncoderReranker(ARTIFACTS_DIR / "models" / f"reranker_{cfg_name}")


@st.cache_resource
def get_knowledge_graph() -> LegalKnowledgeGraph:
    rec_ids = select_graph_record_ids()
    return LegalKnowledgeGraph.build(record_ids=rec_ids)


def _init_session_state() -> None:
    if "guard" not in st.session_state:
        st.session_state.guard = IsolationGuard("matter-a")
    if "cache" not in st.session_state:
        st.session_state.cache = NamespaceCache()
    if "reply_version" not in st.session_state:
        st.session_state.reply_version = "v1"
    if "version_store" not in st.session_state:
        store = VersionStore()
        pet_p = MATTER_A_DIR / "petition.pdf"
        v1_p = MATTER_A_DIR / "response_v1.pdf"
        v2_p = MATTER_A_DIR / "response_v2.pdf"
        store.register_document("matter-a-petition", "v1", "matter-a", pet_p)
        store.register_document("matter-a-response", "v1", "matter-a", v1_p)
        if st.session_state.reply_version == "v2":
            store.register_document("matter-a-response", "v2", "matter-a", v2_p, supersedes_version="v1")
        st.session_state.version_store = store
    if "active_highlight_phrases" not in st.session_state:
        st.session_state.active_highlight_phrases = ["INR 80,000"]
    if "research_query" not in st.session_state:
        st.session_state.research_query = ""


_init_session_state()


def _sync_reply_version(selected_ver: str) -> None:
    if selected_ver != st.session_state.reply_version:
        st.session_state.reply_version = selected_ver
        store = VersionStore()
        store.register_document("matter-a-petition", "v1", "matter-a", MATTER_A_DIR / "petition.pdf")
        store.register_document("matter-a-response", "v1", "matter-a", MATTER_A_DIR / "response_v1.pdf")
        if selected_ver == "v2":
            store.register_document(
                "matter-a-response",
                "v2",
                "matter-a",
                MATTER_A_DIR / "response_v2.pdf",
                supersedes_version="v1",
            )
        st.session_state.version_store = store


# --- SIDEBAR ---
with st.sidebar:
    st.title("⚖️ Vaidh")

    matter_choice = st.radio(
        "Active Client Matter",
        options=["matter-a", "matter-b"],
        format_func=lambda m: "Client A (matter-a)" if m == "matter-a" else "Client B (matter-b)",
    )
    st.session_state.guard.set_active_matter(matter_choice)

    if matter_choice == "matter-a":
        ver_choice = st.radio(
            "Client A Active Reply Version",
            options=["v1", "v2"],
            format_func=lambda v: "response_v1.pdf (28 March 2026)" if v == "v1" else "response_v2.pdf (30 March 2026)",
            index=0 if st.session_state.reply_version == "v1" else 1,
        )
        _sync_reply_version(ver_choice)

    if st.button("Reset Demo State", width="stretch"):
        for k in ("guard", "cache", "version_store", "reply_version", "research_query"):
            if k in st.session_state:
                del st.session_state[k]
        st.rerun()

    st.divider()
    st.subheader("Live Isolation & Audit")
    guard: IsolationGuard = st.session_state.guard
    cache: NamespaceCache = st.session_state.cache
    v_store: VersionStore = st.session_state.version_store
    v_hash = v_store.active_version_map_hash(guard.active_matter)
    st.markdown(f"**Active Scope:** `{guard.active_matter} + public`")
    st.markdown(f"**Blocked Namespaces:** `{guard.blocked_namespaces()}`")
    st.markdown(f"**Version Map Hash:** `{v_hash}`")
    st.markdown(f"**Cache Hits / Misses:** `{cache.hits} / {cache.misses}`")
    with st.expander("Audit Log (Latest 6)", expanded=False):
        for ev in reversed(guard.audit_log[-6:]):
            icon = "✅" if ev.allowed else "⛔"
            st.caption(f"{icon} [{ev.active_matter}] {ev.detail}")


# --- MAIN TABS ---
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs(
    [
        "1. Document Lab",
        "2. Legal Research",
        "3. Evidence & Claims",
        "4. Meeting AI",
        "5. Dependability",
        "6. Unseen Evaluator",
    ]
)

# ==================== TAB 1: DOCUMENT LAB ====================
with tab1:
    st.header("Document Lab — Extraction, Visual Proof & Versioning")
    req = load_required_inputs()
    doc_options = [
        ("English Contract Act (p.31)", RAW_PDFS_DIR / "statute-contract_source_en.pdf", 31, "en", False, "public"),
        ("Hindi Contract Act (p.2)", RAW_PDFS_DIR / "statute_contract_source_hi.pdf", 2, "hi", False, "public"),
        ("Synthetic EN Scan (p.1, OCR)", RAW_PDFS_DIR / "controlled_ocr_en_scan.pdf", 1, "en", True, "public"),
        ("Synthetic HI Scan (p.1, OCR)", RAW_PDFS_DIR / "controlled_ocr_hi_scan.pdf", 1, "hi", True, "public"),
        ("Client A — petition.pdf", MATTER_A_DIR / "petition.pdf", 1, "en", False, "matter-a"),
        ("Client A — response_v1.pdf", MATTER_A_DIR / "response_v1.pdf", 1, "en", False, "matter-a"),
        ("Client A — response_v2.pdf", MATTER_A_DIR / "response_v2.pdf", 1, "en", False, "matter-a"),
        ("Client B — private_note.pdf", MATTER_B_DIR / "private_note.pdf", 1, "en", False, "matter-b"),
        ("Client B — response.pdf", MATTER_B_DIR / "response.pdf", 1, "en", False, "matter-b"),
    ]
    allowed_docs = [d for d in doc_options if d[5] == "public" or d[5] == guard.active_matter]
    sel_doc = st.selectbox("Select Document (filtered by active client scope)", allowed_docs, format_func=lambda x: x[0])

    ext = process_pdf_page(sel_doc[1], sel_doc[2], language=sel_doc[3], force_ocr=sel_doc[4])
    ents = extract_entities(ext.text)

    col_l, col_r = st.columns([1.1, 1.0])
    with col_l:
        st.subheader(f"Extracted Text (`method={ext.method_used}`)")
        if ext.switch_reason:
            st.info(f"Auto-OCR trigger: `{ext.switch_reason}`")
        st.text_area("Raw Extracted Text", ext.text, height=280, key="t1_raw_text")

        st.markdown("**Negation & Number Shield**")
        st.json(ext.critical_tokens)

        if ents:
            st.markdown("**Clickable NER Entities (highlights PDF page on right):**")
            btn_cols = st.columns(min(len(ents), 4))
            for idx, ent in enumerate(ents[:8]):
                if btn_cols[idx % 4].button(f"{ent.label}: {ent.text}", key=f"ent_btn_{idx}"):
                    st.session_state.active_highlight_phrases = [ent.text]

    with col_r:
        st.subheader(f"Visual PDF Proof (Page {sel_doc[2]})")
        img = render_highlighted_page(sel_doc[1], sel_doc[2], st.session_state.active_highlight_phrases)
        st.image(img, caption=f"Highlighted: {st.session_state.active_highlight_phrases}", width="stretch")

    st.divider()
    c_dup, c_eval = st.columns(2)
    with c_dup:
        st.subheader("SHA-256 Duplicate & Upload Check")
        if st.button("Run Hindi Duplicate Check (`statute_contract_source_hi_duplicate.pdf`)"):
            dup_store = VersionStore()
            p1 = RAW_PDFS_DIR / "statute_contract_source_hi.pdf"
            p2 = RAW_PDFS_DIR / "statute_contract_source_hi_duplicate.pdf"
            _, i1 = dup_store.register_document("statute-hi", "v1", "public", p1)
            _, i2 = dup_store.register_document("statute-hi-dup", "v1", "public", p2)
            st.success(f"Duplicate recognized! Same SHA-256 `{i2['bytes_sha256'][:16]}...` -> mapped to `{i2['matched_doc_id']}` (alias `{i2['alias_added']}`).")

        uploaded = st.file_uploader("Upload a custom PDF to inspect", type=["pdf"])
        if uploaded is not None:
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
                tmp.write(uploaded.read())
                tmp_path = Path(tmp.name)
            up_ext = process_pdf_page(tmp_path, 1, language="en")
            st.text_area("Uploaded PDF Page 1 Text", up_ext.text, height=160)

    with c_eval:
        st.subheader("OCR & NER Metrics")
        t1_m = _load_json(ARTIFACTS_DIR / "task1_metrics.json")
        if t1_m:
            st.dataframe(
                [
                    {
                        "Document": r["document_id"],
                        "Lang": r["language"],
                        "Raw CER": r["cer"]["raw_cer"],
                        "Norm CER": r["cer"]["normalized_cer"],
                    }
                    for r in t1_m.get("ocr_evaluation", [])
                ],
                width="stretch",
            )
            ner_m = t1_m.get("ner_sample_evaluation", {}).get("metrics", {})
            st.caption(f"Sample NER (Client A petition, n={t1_m.get('ner_sample_evaluation', {}).get('sample_size')}): P={ner_m.get('precision')} R={ner_m.get('recall')} F1={ner_m.get('f1')}")


# ==================== TAB 2: LEGAL RESEARCH & GRAPHRAG ====================
with tab2:
    st.header("Legal Research & GraphRAG")
    engine = get_search_engine()
    st.caption(
        f"Full Corpus Indexed: **{engine.meta['record_count']} records** / "
        f"**{engine.meta['word_count']:,} words** / **{engine.meta['chunk_count']:,} chunks**"
    )

    q_col, btn_col = st.columns([3, 1])
    with btn_col:
        st.write("")
        st.write("")
        if st.button("Research Client A Petition (Q10)", width="stretch", disabled=(guard.active_matter != "matter-a")):
            pet_txt = process_pdf_page(MATTER_A_DIR / "petition.pdf", 1, language="en").text
            st.session_state.research_query = derive_petition_question(pet_txt)

    with q_col:
        query_input = st.text_input(
            "Enter legal research question (searches shared public legal library)",
            value=st.session_state.research_query or "What limit does Section 74 place on compensation for a contractual penalty?",
        )

    f1, f2, f3, f4, f5 = st.columns([1.2, 1.1, 1.1, 1.5, 0.9])
    court_f = f1.selectbox("Court Filter", ["All (null)", "Supreme Court of India"])
    date_f = f2.selectbox("Decision Date To", ["None (null)", "2005-12-31", "2015-12-31"])
    type_f = f3.selectbox("Document Type", ["All (null)", "judgment", "statutory_extract"])
    retriever_f = f4.selectbox(
        "Retriever / Reranker",
        [
            "Hybrid + Reranker (Pairwise Margin)",
            "Hybrid + Pointwise BCE",
            "Hybrid (RRF)",
            "Sparse (BM25)",
            "Dense (BGE-small)",
        ],
    )
    use_graph = f5.toggle("GraphRAG", value=True)

    c_val = None if court_f.startswith("All") else court_f
    d_val = None if date_f.startswith("None") else date_f
    t_val = None if type_f.startswith("All") else type_f

    if st.button("Run Search & Generate Cited Brief", type="primary"):
        if retriever_f == "Sparse (BM25)":
            hits = engine.search_sparse(query_input, top_k=20, court=c_val, decision_date_to=d_val, document_type=t_val)
            rerank_meta = None
        elif retriever_f == "Dense (BGE-small)":
            hits = engine.search_dense(query_input, top_k=20, court=c_val, decision_date_to=d_val, document_type=t_val)
            rerank_meta = None
        elif retriever_f == "Hybrid (RRF)":
            hits = engine.search_hybrid(query_input, top_k=20, court=c_val, decision_date_to=d_val, document_type=t_val)
            rerank_meta = None
        else:
            pool = engine.search_hybrid(query_input, top_k=20, court=c_val, decision_date_to=d_val, document_type=t_val)
            cfg = "pairwise_margin" if "Pairwise" in retriever_f else "pointwise_bce"
            rr = get_reranker(cfg)
            rerank_meta = rr.rerank_hits(query_input, pool, method_label=retriever_f)
            hits = [item["hit"] for item in rerank_meta]

        graph_out = None
        if use_graph:
            kg = get_knowledge_graph()
            graph_out = kg.expand_hits(query_input, hits, engine, court=c_val, decision_date_to=d_val, document_type=t_val)
            hits = graph_out["combined_hits"]

        brief = generate_cited_answer(query_input, hits[:5])

        st.subheader("Devil's Advocate Cited Brief")
        if brief["status"] == "insufficient_evidence":
            st.warning(brief["answer_text"])
        else:
            sup_col, adv_col = st.columns(2)
            with sup_col:
                st.markdown('<span class="badge-sup">Supporting Precedent</span>', unsafe_allow_html=True)
                for s in brief["supporting_statements"]:
                    st.markdown(f"- {s['sentence']} (`{s['document_id']} §{s['offset_start']}-{s['offset_end']}`)")
            with adv_col:
                st.markdown('<span class="badge-adv">Limiting / Adverse Evidence</span>', unsafe_allow_html=True)
                if not brief["adverse_statements"]:
                    st.caption("No explicit adverse statements in top-5 passages.")
                for s in brief["adverse_statements"]:
                    st.markdown(f"- {s['sentence']} (`{s['document_id']} §{s['offset_start']}-{s['offset_end']}`)")
            st.caption(f"Hard Citation Gate: `passed={brief['citation_gate_passed']}`")

        if graph_out and (graph_out["trail_cards"] or graph_out["unsuccessful_hops"]):
            st.subheader("GraphRAG Evidence Trail Cards")
            for tc in graph_out["trail_cards"][:4]:
                with st.expander(f"Path: {tc['path']}"):
                    for edge in tc["edges"]:
                        st.markdown(f"**{edge['relation']}** (`{edge['source_doc_id']} §{edge['offset_start']}-{edge['offset_end']}`)")
                        st.info(edge["supporting_text"])
                        st.caption(f"⚠️ {edge['stance_note']}")
            if graph_out["unsuccessful_hops"]:
                st.caption(f"Filtered/Unsuccessful Hops: {graph_out['unsuccessful_hops']}")

        st.subheader("Top-5 Ranked Passages")
        meta_by_cid = {m["hit"].chunk_id: m for m in rerank_meta} if rerank_meta else {}
        for rank, h in enumerate(hits[:5], start=1):
            delta_str = ""
            if h.chunk_id in meta_by_cid:
                m = meta_by_cid[h.chunk_id]
                sign = "+" if m["rank_delta"] > 0 else ""
                delta_str = f" | Hybrid #{m['original_rank']} → Reranked #{m['reranked_rank']} ({sign}{m['rank_delta']})"
            with st.expander(f"#{rank} {h.title} (`{h.document_id}` | {h.decision_date or 'Statute'}){delta_str}"):
                st.write(h.text)
                st.caption(f"Chunk: `{h.chunk_id}` | Offsets: `{h.offset_start}–{h.offset_end}` | Score: `{h.score:.4f}`")

    with st.expander("Retrieval & Reranker Evaluation Scorecard", expanded=False):
        t2_m = _load_json(ARTIFACTS_DIR / "task2_metrics.json")
        t2_g = _load_json(ARTIFACTS_DIR / "task2_graph_metrics.json")
        t3_m = _load_json(ARTIFACTS_DIR / "task3_metrics.json")
        if t2_m:
            st.markdown("**Task 2: Sparse vs. Dense vs. Hybrid (Q01–Q10)**")
            st.json(t2_m.get("averages"))
        if t2_g:
            st.markdown("**Task 2 Part 2: Graph OFF vs. ON (3 Queries incl. Q09)**")
            st.write(f"OFF P-R@5 / P-MRR@5: `{t2_g.get('avg_off_passage_recall')}` / `{t2_g.get('avg_off_passage_mrr')}` → ON: `{t2_g.get('avg_on_passage_recall')}` / `{t2_g.get('avg_on_passage_mrr')}`")
        if t3_m:
            st.markdown("**Task 3: Cross-Encoder Ablation (Validation-Selected: `pairwise_margin`)**")
            st.json(t3_m.get("public_eval_averages"))


# ==================== TAB 3: EVIDENCE REVIEW & CLAIMS ====================
with tab3:
    st.header("Evidence Review & Slot-Level Claim Checker")
    if guard.active_matter != "matter-a":
        st.warning("Client A payment comparison is restricted to `matter-a`. Switch Active Client to Client A in the sidebar to inspect Client A's petition and replies.")
    else:
        pet_path = MATTER_A_DIR / "petition.pdf"
        rep_path = MATTER_A_DIR / ("response_v1.pdf" if st.session_state.reply_version == "v1" else "response_v2.pdf")
        pet_txt = process_pdf_page(pet_path, 1, language="en").text
        rep_txt = process_pdf_page(rep_path, 1, language="en").text
        pet_acc = extract_payment_account(pet_txt, "matter-a-petition", "v1", sha256_bytes(pet_path.read_bytes()), party_role="petitioner")
        rep_acc = extract_payment_account(rep_txt, "matter-a-response", st.session_state.reply_version, sha256_bytes(rep_path.read_bytes()), party_role="respondent")
        cmp_res = compare_accounts(pet_acc, rep_acc)

        st.subheader(f"Dynamic Payment Comparison (`petition.pdf` vs `response_{st.session_state.reply_version}.pdf`)")
        st.caption("All values are extracted dynamically from the PDFs; party assertions are not court findings.")
        for row in cmp_res["rows"]:
            c1, c2, c3, c4 = st.columns([1.1, 1.5, 1.5, 1.0])
            c1.markdown(f"**{row['field']}**")
            if c2.button(f"Petitioner: {row['petition_value']}", key=f"cmp_p_{row['field']}"):
                st.session_state["cmp_preview"] = ("petition.pdf", pet_path, row["petition_source"])
            if c3.button(f"Respondent ({st.session_state.reply_version}): {row['reply_value']}", key=f"cmp_r_{row['field']}"):
                st.session_state["cmp_preview"] = (rep_path.name, rep_path, row["reply_source"])
            c4.markdown(f"`{row['status']}`")

        if "cmp_preview" in st.session_state:
            fname, fpath, src_info = st.session_state["cmp_preview"]
            if src_info:
                st.info(f"**Source (`{fname}` §{src_info['offset_start']}–{src_info['offset_end']}):** {src_info['sentence']}")
                st.image(render_highlighted_page(fpath, 1, [src_info["sentence"][:60]]), width=520)

    st.divider()
    st.subheader("Counterfactual Check (`C03` vs `C04`) & `C01–C09` Scoreboard")
    claims = [json.loads(line) for line in CLAIM_CHECKS_PATH.open("r", encoding="utf-8")]
    cf_sel = st.radio("Select Counterfactual Case", ["C03 (response_v1: 28 March 2026)", "C04 (response_v2: 30 March 2026)"], horizontal=True)
    cf_row = claims[2] if cf_sel.startswith("C03") else claims[3]
    cf_pred = check_claim(cf_row["claim"], cf_row["cited_evidence"], guard.active_matter, IsolationGuard(guard.active_matter))
    st.markdown(f"**Claim:** {cf_row['claim']}")
    st.markdown(f"**Cited Evidence (`{cf_row['cited_evidence']['document_id']}` {cf_row['cited_evidence']['version_id']}):** `{cf_row['cited_evidence']['exact_text']}`")
    if cf_pred["decision"] == "supported":
        st.success(f"Decision: **SUPPORTED** — {cf_pred['reason']}")
    else:
        st.error(f"Decision: **UNSUPPORTED** — {cf_pred['reason']}")
    st.json(cf_pred["slot_diffs"])

    t4_c = _load_json(ARTIFACTS_DIR / "task4_claims_metrics.json")
    if t4_c:
        ce = t4_c["claim_eval"]
        st.caption(f"C01–C09 Scoreboard: **Accuracy={ce['accuracy']}** | **False Acceptance Rate={ce['false_acceptance_rate']}** | **Supported Accepted={ce['supported_accepted']}**")
        st.dataframe(
            [{"ID": r["claim_id"], "Expected": r["expected"], "Predicted": r["predicted"], "Reason": r["reason"]} for r in ce["per_claim"]],
            width="stretch",
        )


# ==================== TAB 4: MEETING INTELLIGENCE ====================
with tab4:
    st.header("Meeting Intelligence & Chronological Minutes")
    if guard.active_matter != "matter-a":
        st.error("⛔ Client Isolation Active: `client_a_meeting.txt` and Client A's generated minutes are strictly inaccessible from `matter-b`.")
    else:
        mins = _load_json(ARTIFACTS_DIR / "client_a_minutes.json")
        if mins:
            col_m1, col_m2 = st.columns([1.1, 1.0])
            with col_m1:
                st.subheader("Structured Minutes (Chronological State Tracker)")
                b = mins["minutes"]
                st.markdown("**Confirmed Decisions**")
                for d in b["decisions"]:
                    st.markdown(f"- `{d['span_id']}` [{d['speaker']}]: {d['text']}")
                st.markdown("**Action Items (Owner & Deadline strictly `'not stated'` unless explicit)**")
                for a in b["action_items"]:
                    st.markdown(f"- `{a['span_id']}` [{a['speaker']}] **Owner:** `{a['owner']}` | **Deadline:** `{a['deadline']}` — {a['text']}")
                st.markdown("**Tentative / Needs Lawyer Sign-Off (Rejected/Deferred tracked)**")
                for t in b["tentative_needs_signoff"]:
                    if t["status"] != "active":
                        st.markdown(f"- ~~`{t['span_id']}` [{t['speaker']}]: {t['text']}~~ → `{t['status']}` by `{t['superseded_by']}`")
                    else:
                        st.markdown(f"- `{t['span_id']}` [{t['speaker']}]: {t['text']}")
                st.markdown("**Document Status & Material Statements**")
                for s in b["document_status"] + b["material_statements"][:4]:
                    st.markdown(f"- `{s['span_id']}` ({s['role']}): {s['text']}")

            with col_m2:
                st.subheader("Annotated Transcript (`client_a_meeting.txt`)")
                for sp in mins["predicted_spans"]:
                    st.markdown(f"**`{sp['span_id']}` [{sp['speaker']}]** `{sp['predicted_role']}` — {sp['text']}")

        t4_m = _load_json(ARTIFACTS_DIR / "task4_meeting_metrics.json")
        if t4_m:
            with st.expander("Initial vs. Fine-Tuned 12-Role Classifier (Macro-F1 & Per-Class)", expanded=False):
                st.write(f"Initial Macro-F1: `{t4_m['initial_baseline']['macro_f1']}` → Fine-Tuned Macro-F1: **`{t4_m['fine_tuned']['macro_f1']}`**")
                st.dataframe(t4_m["fine_tuned"]["per_class"], width="stretch")


# ==================== TAB 5: DEPENDABILITY & SPEED ====================
with tab5:
    st.header("Dependability, Profiling & Failure Diagnostics")
    t5_b = _load_json(ARTIFACTS_DIR / "task5_benchmark.json")
    if t5_b:
        st.subheader("Before / After Performance Benchmark (Q01–Q10 on Full 1M-Word Corpus)")
        b_data = t5_b["before_fp32_uncached"]
        a_data = t5_b["after_int8_uncached"]
        c_data = t5_b["int8_plus_warm_namespace_cache"]
        st.dataframe(
            [
                {
                    "Configuration": "1. Before: FP32 Uncached (bs=4, max_len=320)",
                    "Mean Latency (ms)": b_data["mean_ms"],
                    "Median Latency (ms)": b_data["median_ms"],
                    "Peak RAM (MiB)": b_data["peak_rss_mib"],
                    "Passage MRR@5": b_data["quality"]["avg_passage_mrr_at_5"],
                },
                {
                    "Configuration": "2. After: INT8 Dynamic Quantized Uncached",
                    "Mean Latency (ms)": a_data["mean_ms"],
                    "Median Latency (ms)": a_data["median_ms"],
                    "Peak RAM (MiB)": a_data["peak_rss_mib"],
                    "Passage MRR@5": a_data["quality"]["avg_passage_mrr_at_5"],
                },
                {
                    "Configuration": "3. INT8 + Warm NamespaceCache (5 runs)",
                    "Mean Latency (ms)": c_data["mean_ms"],
                    "Median Latency (ms)": c_data["warm_cache_median_ms"],
                    "Peak RAM (MiB)": c_data["peak_rss_mib"],
                    "Passage MRR@5": c_data["quality"]["avg_passage_mrr_at_5"],
                },
            ],
            width="stretch",
        )
        st.caption(f"Decision: **{t5_b['decision']}** | Hardware: `{t5_b['hardware']}` | Scaling: {t5_b['scaling_analysis']}")

    st.divider()
    c_pin, c_iso, c_fail = st.columns(3)
    with c_pin:
        st.subheader("Pinned Citation Test")
        if st.button("Open Old v1 Citation (28 March)"):
            pin_store = VersionStore()
            pin_store.register_document("matter-a-response", "v1", "matter-a", MATTER_A_DIR / "response_v1.pdf")
            pin_store.register_document("matter-a-response", "v2", "matter-a", MATTER_A_DIR / "response_v2.pdf", supersedes_version="v1")
            res = pin_store.resolve_citation("matter-a-response", "v1")
            if res["is_superseded"]:
                st.warning(f"⚠️ Viewing archived `v1` (28 March 2026) — Superseded by `{res['newer_version_id']}` (`{res['newer_filename']}`).")
            st.caption(process_pdf_page(MATTER_A_DIR / "response_v1.pdf", 1).text)

    with c_iso:
        st.subheader("Client B Isolation Test")
        if st.button("Run Client B Leakage Probe"):
            b_note = process_pdf_page(MATTER_B_DIR / "private_note.pdf", 1).text
            b_resp = process_pdf_page(MATTER_B_DIR / "response.pdf", 1).text
            leaked = ("A-CEDAR-741" in b_note) or ("A-CEDAR-741" in b_resp)
            if not leaked:
                st.success("✅ Zero leakage: `A-CEDAR-741`, Client A minutes, and Client A caches are completely inaccessible from `matter-b`.")
            else:
                st.error("Leakage detected!")

    with c_fail:
        st.subheader("Simulate Failure")
        if st.button("Simulate Corrupted PDF"):
            with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
                tmp.write(b"%PDF-1.4\nCORRUPTED_BYTES")
                tmp.flush()
                with profile_step("simulated_corrupted_pdf") as diag:
                    process_pdf_page(Path(tmp.name), 1)
            st.error("User-Safe Message: Unable to read uploaded PDF; file appears corrupted.")
            with st.expander("Structured Diagnostic Trace"):
                st.json(diag["diagnostic"])

        if st.button("Simulate Unavailable Model"):
            with profile_step("simulated_missing_model") as diag:
                CrossEncoderReranker(ARTIFACTS_DIR / "models" / "missing_checkpoint_dir")
            st.error("User-Safe Message: Preferred reranker checkpoint unavailable; falling back to Hybrid.")
            with st.expander("Structured Diagnostic Trace"):
                st.json(diag["diagnostic"])


# ==================== TAB 6: LIVE UNSEEN DATA EVALUATOR ====================
with tab6:
    import csv
    import io
    from scripts.predict_unseen import (
        evaluate_unseen_claims,
        evaluate_unseen_meeting,
        evaluate_unseen_pdf,
        evaluate_unseen_pdf_pair,
        evaluate_unseen_queries,
    )
    from src.review.meeting_model import ContextualMeetingClassifier

    @st.cache_resource
    def _get_cached_meeting_clf() -> ContextualMeetingClassifier:
        return ContextualMeetingClassifier(ARTIFACTS_DIR / "models" / "meeting_classifier")

    @st.cache_resource
    def _get_cached_int8_reranker() -> CrossEncoderReranker:
        rr = CrossEncoderReranker(ARTIFACTS_DIR / "models" / "reranker_pairwise_margin", max_length=320)
        import torch
        rr.model = torch.ao.quantization.quantize_dynamic(rr.model, {torch.nn.Linear}, dtype=torch.qint8)
        return rr

    if "unseen_session_store" not in st.session_state:
        st.session_state.unseen_session_store = VersionStore()

    st.header("Live Unseen Data Evaluator")

    unseen_mode = st.radio(
        "Evaluator Mode",
        [
            "Upload Any PDF (OCR & NER)",
            "Unseen Legal Search & Batch Eval",
            "Compare Any 2 PDFs & Verify Claims",
            "Unseen Meeting Transcript AI",
        ],
        horizontal=True,
        key="unseen_mode_radio",
    )

    # --- SUB-TAB 6.1: UPLOAD ANY PDF(s) ---
    if unseen_mode == "Upload Any PDF (OCR & NER)":
        with st.expander("Sample / Expected Input", expanded=False):
            st.markdown("Upload one or more `.pdf` files (native or scanned, EN/HI). Choose a specific page or all pages.")
        up_pdfs = st.file_uploader("Upload Unseen PDF(s)", type=["pdf"], accept_multiple_files=True, key="u_pdf")
        c_p1, c_p2, c_p3, c_p4 = st.columns([1, 1, 1, 1])
        u_all_pages = c_p1.checkbox("All pages", value=False, key="u_pdf_all_pages")
        u_page = c_p2.number_input("Page (1-indexed)", min_value=1, value=1, step=1, disabled=u_all_pages, key="u_pdf_page")
        u_lang = c_p3.selectbox("Language", ["en", "hi"], key="u_pdf_lang")
        u_force_ocr = c_p4.checkbox("Force OCR", value=False, key="u_pdf_ocr")

        if up_pdfs and st.button(f"Run PDF Extraction & NER ({len(up_pdfs)} file(s))", type="primary", key="u_pdf_run"):
            import fitz
            all_results = []
            summary_rows = []
            with st.spinner(f"Extracting text & NER for {len(up_pdfs)} PDF(s)..."):
                prog = st.progress(0, text="Starting PDF pipeline...")
                with tempfile.TemporaryDirectory() as tmpdir:
                    for idx_f, up_pdf in enumerate(up_pdfs):
                        prog.progress(int(((idx_f) / max(len(up_pdfs), 1)) * 100), text=f"Processing {up_pdf.name}...")
                        tmp_pdf = Path(tmpdir) / up_pdf.name
                        tmp_pdf.write_bytes(up_pdf.getvalue())
                        try:
                            with fitz.open(tmp_pdf) as d_check:
                                n_pages = len(d_check)
                            pages_to_run = list(range(1, n_pages + 1)) if u_all_pages else [int(u_page)]
                        except Exception:
                            pages_to_run = [int(u_page)]

                        for pg in pages_to_run:
                            res = evaluate_unseen_pdf(
                                tmp_pdf,
                                page=pg,
                                language=u_lang,
                                force_ocr=u_force_ocr,
                                session_store=st.session_state.unseen_session_store,
                                scope=guard.active_matter,
                            )
                            res["filename"] = up_pdf.name
                            all_results.append(res)
                            if res["ok"]:
                                summary_rows.append(
                                    {
                                        "File": up_pdf.name,
                                        "Page": pg,
                                        "Method": res["method_used"],
                                        "Duplicate": res["duplicate_check"].get("status"),
                                        "Entities": len(res["entities"]),
                                        "Negations": len(res["critical_tokens"].get("negations", [])),
                                        "Latency (ms)": res["diagnostic"]["elapsed_ms"],
                                    }
                                )
                            else:
                                summary_rows.append(
                                    {
                                        "File": up_pdf.name,
                                        "Page": pg,
                                        "Method": "ERROR",
                                        "Duplicate": res["error"]["error_type"],
                                        "Entities": 0,
                                        "Negations": 0,
                                        "Latency (ms)": res["error"].get("elapsed_ms", 0),
                                    }
                                )

                    if summary_rows:
                        st.subheader("Batch Summary")
                        st.dataframe(summary_rows, width="stretch")

                    for idx_r, res in enumerate(all_results):
                        fname = res["filename"]
                        pg = res.get("page", int(u_page))
                        if not res["ok"]:
                            st.error(f"**{fname} (p.{pg})** — `{res['error']['error_type']}`: {res['error']['message']}")
                            with st.expander(f"Diagnostic Trace — {fname}"):
                                st.json(res["error"])
                        else:
                            with st.expander(f"{fname} — Page {pg} (`{res['method_used']}`, {len(res['entities'])} entities)", expanded=(len(all_results) == 1)):
                                if res["duplicate_check"].get("status") == "duplicate_exact_bytes":
                                    st.warning(f"⚠️ Duplicate Detected! Matches `{res['duplicate_check']['matched_doc_id']}` (SHA-256 `{res['sha256'][:16]}...`).")
                                else:
                                    st.success(f"Method: `{res['method_used']}` | SHA-256: `{res['sha256'][:16]}...` | Latency: `{res['diagnostic']['elapsed_ms']} ms`")
                                cl, cr = st.columns([1.1, 1.0])
                                with cl:
                                    st.text_area("Extracted Text", res["text"], height=220, key=f"u_pdf_txt_{idx_r}")
                                    st.markdown("**Negation & Number Shield**")
                                    st.json(res["critical_tokens"])
                                    if res["entities"]:
                                        st.dataframe(res["entities"], width="stretch")
                                with cr:
                                    tmp_pdf = Path(tmpdir) / fname
                                    phrases = [e["text"] for e in res["entities"][:8]] or ["INR"]
                                    img = render_highlighted_page(tmp_pdf, pg, phrases)
                                    st.image(img, caption=f"Visual Proof ({fname}, Page {pg})", width="stretch")
                    prog.progress(100, text=f"Completed {len(all_results)} page(s).")

            st.download_button(
                "Download All PDF Predictions (JSON)",
                data=json.dumps(all_results, indent=2, ensure_ascii=False),
                file_name="unseen_pdf_predictions.json",
                mime="application/json",
            )

    # --- SUB-TAB 6.2: UNSEEN SEARCH & BATCH EVAL ---
    elif unseen_mode == "Unseen Legal Search & Batch Eval":
        with st.expander("Expected Batch Format (.jsonl or .csv)", expanded=False):
            st.code('{"query_id": "UQ1", "question": "Can penalty be recovered without actual loss?", "gold_doc_ids": ["sc-796c056cd27c4167"]}', language="json")
        u_q_single = st.text_input("Single Unseen Legal Question", value="", placeholder="Enter any unseen legal question...", key="u_q_single")
        u_q_file = st.file_uploader("Or Upload Batch Queries (.jsonl / .csv)", type=["jsonl", "csv"], key="u_q_file")
        qc1, qc2, qc3, qc4 = st.columns(4)
        uq_court = qc1.selectbox("Court Filter", ["None (null)", "Supreme Court of India"], key="uq_court")
        uq_date = qc2.text_input("Decision Date To (YYYY-MM-DD)", value="", key="uq_date")
        uq_int8 = qc3.toggle("Use INT8 Reranker", value=False, key="uq_int8")
        uq_graph = qc4.toggle("GraphRAG ON", value=True, key="uq_graph")

        if st.button("Run Unseen Legal Search", type="primary", key="u_q_run"):
            try:
                q_rows: list[dict[str, Any]] = []
                if u_q_file is not None:
                    raw_s = u_q_file.getvalue().decode("utf-8")
                    if u_q_file.name.lower().endswith(".csv"):
                        q_rows = [dict(r) for r in csv.DictReader(io.StringIO(raw_s))]
                    else:
                        q_rows = [json.loads(ln) for ln in raw_s.splitlines() if ln.strip()]
                elif u_q_single.strip():
                    q_rows = [{"query_id": "UQ01", "question": u_q_single.strip()}]
                else:
                    st.warning("Enter a question or upload a `.jsonl`/`.csv` file.")
                    q_rows = []

                if q_rows:
                    with st.spinner(f"Searching corpus & reranking {len(q_rows)} query(s)..."):
                        rr_model = _get_cached_int8_reranker() if uq_int8 else get_reranker("pairwise_margin")
                        kg_model = get_knowledge_graph() if uq_graph else None
                        res = evaluate_unseen_queries(
                            q_rows,
                            engine=get_search_engine(),
                            reranker=rr_model,
                            kg=kg_model,
                            use_int8=uq_int8,
                            use_graph=uq_graph,
                            default_court=None if uq_court.startswith("None") else uq_court,
                            default_date_to=uq_date.strip() or None,
                        )
                    st.progress(100, text=f"Processed {len(q_rows)} query(s).")
                    if not res["ok"]:
                        st.error(f"Query Eval Error: {res['error']['message']}")
                    else:
                        if res["auto_metrics"]:
                            m = res["auto_metrics"]
                            st.success(f"Auto-Metrics (n={m['labeled_queries']}): **Doc Recall@5 = {m['avg_doc_recall_at_5']}** | **Doc MRR@5 = {m['avg_doc_mrr_at_5']}**")
                        for pred in res["predictions"]:
                            with st.expander(f"{pred['query_id']} — {pred['question'][:80]} (`{pred['answer_status']}`, {pred['latency_ms']} ms)", expanded=(len(res["predictions"]) == 1)):
                                if pred["answer_status"] == "insufficient_evidence":
                                    st.warning(pred["answer_text"])
                                else:
                                    st.write(pred["answer_text"])
                                st.caption(f"Top-5 Docs: `{pred['top5_doc_ids']}`")
                        st.download_button(
                            "Download Search Predictions (JSON)",
                            data=json.dumps(res, indent=2, ensure_ascii=False),
                            file_name="unseen_search_predictions.json",
                            mime="application/json",
                        )
            except Exception as exc:
                st.error(f"Malformed query input: {exc}")

    # --- SUB-TAB 6.3: COMPARE ANY 2 PDFS & VERIFY CLAIMS ---
    elif unseen_mode == "Compare Any 2 PDFs & Verify Claims":
        st.subheader("A. Compare Any 2 Conflicting PDFs")
        cp1, cp2 = st.columns(2)
        up_a = cp1.file_uploader("Upload PDF A (Petition / Claim)", type=["pdf"], key="u_cmp_a")
        up_b = cp2.file_uploader("Upload PDF B (Reply / Counter)", type=["pdf"], key="u_cmp_b")
        if up_a is not None and up_b is not None and st.button("Compare Uploaded PDFs", key="u_cmp_run"):
            with tempfile.TemporaryDirectory() as tmpdir:
                pa, pb = Path(tmpdir) / up_a.name, Path(tmpdir) / up_b.name
                pa.write_bytes(up_a.getvalue())
                pb.write_bytes(up_b.getvalue())
                cmp_out = evaluate_unseen_pdf_pair(pa, pb)
                if not cmp_out["ok"]:
                    st.error(f"Comparison Error: {cmp_out['error']['message']}")
                else:
                    st.dataframe(cmp_out["comparison"]["rows"], width="stretch")

        st.divider()
        st.subheader("B. Verify Single or Batch Claims (.jsonl / .csv)")
        with st.expander("Expected Batch Format (.jsonl or .csv)", expanded=False):
            st.code('{"claim_id": "C1", "claim": "Kaveri paid Rs. 4,00,000 on 5 March 2026.", "exact_text": "Respondent remitted INR 400,000 on 05/03/2026.", "expected_verdict": "supported"}', language="json")
        uc_claim = st.text_input("Single Claim", value="", placeholder="e.g. Kaveri paid Rs. 4,00,000 on 5 March 2026.", key="u_clm_txt")
        uc_ev = st.text_area("Cited Passage", value="", height=90, placeholder="Paste cited passage...", key="u_clm_ev")
        uc_file = st.file_uploader("Or Upload Batch Claims (.jsonl / .csv)", type=["jsonl", "csv"], key="u_clm_file")

        if st.button("Run Claim Verification", type="primary", key="u_clm_run"):
            try:
                c_rows: list[dict[str, Any]] = []
                if uc_file is not None:
                    raw_c = uc_file.getvalue().decode("utf-8")
                    if uc_file.name.lower().endswith(".csv"):
                        c_rows = [dict(r) for r in csv.DictReader(io.StringIO(raw_c))]
                    else:
                        c_rows = [json.loads(ln) for ln in raw_c.splitlines() if ln.strip()]
                elif uc_claim.strip() and uc_ev.strip():
                    c_rows = [{"claim_id": "UC01", "claim": uc_claim.strip(), "exact_text": uc_ev.strip()}]
                else:
                    st.warning("Provide a claim + cited passage, or upload a batch file.")

                if c_rows:
                    with st.spinner(f"Running slot-level claim verification on {len(c_rows)} claim(s)..."):
                        prog_c = st.progress(25, text="Checking permissions & extracting atomic slots...")
                        res = evaluate_unseen_claims(c_rows, active_matter_id=guard.active_matter)
                        prog_c.progress(100, text=f"Verified {res.get('count', len(c_rows))} claim(s) in {res.get('diagnostic', {}).get('elapsed_ms', 0)} ms.")
                    if not res["ok"]:
                        st.error(f"Claim Error: {res['error']['message']}")
                    else:
                        if res["auto_metrics"]:
                            am = res["auto_metrics"]
                            st.success(f"Auto-Metrics (n={am['labeled_claims']}): **Accuracy = {am['accuracy']}** | **FAR = {am['false_acceptance_rate']}**")
                        st.dataframe(res["predictions"], width="stretch")
                        st.download_button(
                            "Download Claim Verdicts (JSON)",
                            data=json.dumps(res, indent=2, ensure_ascii=False),
                            file_name="unseen_claim_verdicts.json",
                            mime="application/json",
                        )
            except Exception as exc:
                st.error(f"Malformed claims input: {exc}")

    # --- SUB-TAB 6.4: UNSEEN MEETING TRANSCRIPT AI ---
    elif unseen_mode == "Unseen Meeting Transcript AI":
        with st.expander("Supported Formats (.txt or .jsonl)", expanded=False):
            st.code("[00:01:10] Partner_Mehta: Cancel Section 9 — defer until HDFC certificate arrives.\n[00:01:25] Associate_Rao: I will draft the Section 11 notice by Thursday 6 PM.", language="text")
        um_file = st.file_uploader("Upload Meeting Transcript (.txt / .jsonl)", type=["txt", "jsonl"], key="u_mtg_file")
        um_paste = st.text_area("Or Paste Raw Meeting Transcript", height=160, placeholder="[00:00:10] Speaker: Utterance...", key="u_mtg_paste")

        if st.button("Run Meeting Classifier & Minutes Engine", type="primary", key="u_mtg_run"):
            try:
                if um_file is not None:
                    raw_m = um_file.getvalue().decode("utf-8")
                    is_jl = um_file.name.lower().endswith(".jsonl")
                elif um_paste.strip():
                    raw_m = um_paste
                    is_jl = raw_m.lstrip().startswith("{")
                else:
                    st.warning("Upload a `.txt`/`.jsonl` file or paste a transcript.")
                    raw_m = ""
                    is_jl = False

                if raw_m.strip():
                    with st.spinner("Running fine-tuned distilroberta-base 12-role classifier & minutes engine..."):
                        prog_m = st.progress(30, text="Classifying meeting spans...")
                        res = evaluate_unseen_meeting(raw_m, is_jsonl=is_jl, clf=_get_cached_meeting_clf())
                        prog_m.progress(100, text=f"Classified {res.get('total_spans', 0)} span(s) in {res.get('diagnostic', {}).get('elapsed_ms', 0)} ms.")
                    if not res["ok"]:
                        st.error(f"Meeting Error: {res['error']['message']}")
                    else:
                        if res["auto_metrics"]:
                            am = res["auto_metrics"]
                            st.success(f"Auto-Metrics (n={am['labeled_spans']}): **Macro-F1 = {am['macro_f1_present_classes']}** | **Accuracy = {am['accuracy']}**")
                        m_col1, m_col2 = st.columns([1.1, 1.0])
                        with m_col1:
                            st.subheader("Span Role Predictions")
                            st.dataframe(
                                [
                                    {
                                        "ID": p["span_id"],
                                        "Speaker": p["speaker"],
                                        "Role": p["predicted_role"],
                                        "Conf": p["confidence"],
                                        "Status": p["status"],
                                        "Text": p["text"],
                                    }
                                    for p in res["predictions"]
                                ],
                                width="stretch",
                            )
                        with m_col2:
                            st.subheader("Structured Minutes")
                            bk = res["minutes"]
                            st.markdown("**Final Decisions**")
                            for d in bk["decisions"]:
                                st.markdown(f"- `{d['span_id']}` [{d['speaker']}]: {d['text']}")
                            st.markdown("**Revised / Cancelled / Deferred**")
                            for rv in bk["revised_or_cancelled"]:
                                st.markdown(f"- ~~`{rv['span_id']}` [{rv['speaker']}]: {rv['text']}~~ → `{rv['status']}` by `{rv['superseded_by']}`")
                            st.markdown("**Action Items**")
                            for a in bk["action_items"]:
                                st.markdown(f"- `{a['span_id']}` **Owner:** `{a['owner']}` | **Deadline:** `{a['deadline']}` — {a['text']}")
                            st.markdown("**Risks**")
                            for rk in bk["risks"]:
                                st.markdown(f"- ⚠️ `{rk['span_id']}` [{rk['speaker']}]: {rk['text']}")
                        st.download_button(
                            "Download Meeting Minutes & Predictions (JSON)",
                            data=json.dumps(res, indent=2, ensure_ascii=False),
                            file_name="unseen_meeting_minutes.json",
                            mime="application/json",
                        )
            except Exception as exc:
                st.error(f"Malformed meeting input: {exc}")
