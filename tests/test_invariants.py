"""Phase 1 & Cross-Task Invariant Tests for Vaidh."""

from __future__ import annotations

import json
import pytest

from src.core.config import (
    CORPUS_PATH,
    OCR_GT_PATH,
    RAW_PDFS_DIR,
    MATTER_A_DIR,
    MATTER_B_DIR,
    load_required_inputs,
)
from src.core.isolation import ClientIsolationError, IsolationGuard, NamespaceCache
from src.ingestion.ner_extractor import extract_entities, evaluate_entities
from src.ingestion.pdf_processor import (
    compute_cer,
    extract_critical_tokens,
    process_pdf_page,
)
from src.ingestion.version_store import VersionStore
from src.retrieval.chunker import load_and_chunk_corpus


def test_isolation_guard_and_namespace_cache():
    guard = IsolationGuard(active_matter="matter-a")
    assert guard.check_access("public", "search", "sc-001") is True
    assert guard.check_access("matter-a", "read", "petition.pdf") is True
    with pytest.raises(ClientIsolationError):
        guard.check_access("matter-b", "read", "private_note.pdf")

    guard.set_active_matter("matter-b")
    with pytest.raises(ClientIsolationError):
        guard.check_access("matter-a", "read", "client_a_meeting.txt")

    cache = NamespaceCache()
    key_a = cache.make_key("matter-a", "v1hash", "invoice query", None)
    cache.set(key_a, {"answer": "A-CEDAR-741"}, expected_matter="matter-a")
    with pytest.raises(ClientIsolationError):
        cache.get(key_a, expected_matter="matter-b")


def test_version_store_duplicate_and_superseding():
    store = VersionStore()
    req = load_required_inputs()
    orig_path = RAW_PDFS_DIR.parent.parent / req["duplicate_check"]["original"]
    alias_path = RAW_PDFS_DIR.parent.parent / req["duplicate_check"]["alias"]

    v1, info1 = store.register_document("statute-hi", "v1", "public", orig_path)
    assert info1["status"] == "registered_new"
    v_dup, info_dup = store.register_document("statute-hi-alias", "v1", "public", alias_path)
    assert info_dup["status"] == "duplicate_exact_bytes"
    assert v_dup.doc_id == "statute-hi"
    assert alias_path.name in v1.aliases

    r1, _ = store.register_document("matter-a-response", "v1", "matter-a", MATTER_A_DIR / "response_v1.pdf")
    r2, _ = store.register_document(
        "matter-a-response",
        "v2",
        "matter-a",
        MATTER_A_DIR / "response_v2.pdf",
        supersedes_version="v1",
    )
    assert r2.is_current is True
    old_res = store.resolve_citation("matter-a-response", "v1")
    assert old_res["found"] is True
    assert old_res["is_superseded"] is True
    assert old_res["newer_version_id"] == "v2"
    assert old_res["newer_filename"] == "response_v2.pdf"


def test_critical_token_shield_preserves_negation_and_amounts():
    sample = "The buyer shall not withhold INR 80,000 after 28 March 2026 under Section 74."
    tokens = extract_critical_tokens(sample)
    assert "not" in [t.lower() for t in tokens["negations"]]
    assert any("80,000" in a for a in tokens["amounts"])
    assert "28 March 2026" in tokens["dates"]
    assert "Section 74" in tokens["sections"]


def test_pdf_processing_and_ocr_cer():
    # 1. Public English statute page 31
    en_stat = process_pdf_page(RAW_PDFS_DIR / "statute-contract_source_en.pdf", 31, language="en")
    assert len(en_stat.text.strip()) > 100

    # 2. Public Hindi statute page 2
    hi_stat = process_pdf_page(RAW_PDFS_DIR / "statute_contract_source_hi.pdf", 2, language="hi")
    assert len(hi_stat.text.strip()) > 50

    # 3. Synthetic OCR scans vs ground truth
    gt_rows = [json.loads(line) for line in OCR_GT_PATH.open("r", encoding="utf-8")]
    for row in gt_rows:
        pdf_path = RAW_PDFS_DIR.parent.parent / row["path"]
        res = process_pdf_page(pdf_path, row["page"], language=row["language"], force_ocr=True)
        cer = compute_cer(res.text, row["reference_text"])
        max_cer = 0.05 if row["language"] == "en" else 0.25
        assert cer["normalized_cer"] < max_cer, f"High CER on {row['document_id']}: {cer}"

    # 4. Five one-page client PDFs
    for p in [
        MATTER_A_DIR / "petition.pdf",
        MATTER_A_DIR / "response_v1.pdf",
        MATTER_A_DIR / "response_v2.pdf",
        MATTER_B_DIR / "private_note.pdf",
        MATTER_B_DIR / "response.pdf",
    ]:
        res = process_pdf_page(p, 1, language="en")
        assert len(res.text.strip()) > 50


def test_ner_on_client_a_petition():
    res = process_pdf_page(MATTER_A_DIR / "petition.pdf", 1, language="en")
    ents = extract_entities(res.text)
    gold = [("AMOUNT", "INR 80,000")]
    metrics = evaluate_entities(ents, gold)
    assert metrics["tp"] >= 1


def test_corpus_chunker_exact_coverage_and_offsets():
    chunks, stats = load_and_chunk_corpus(CORPUS_PATH)
    assert stats["total_records"] == 244
    assert stats["total_source_words"] >= 950_000

    # Verify exact Unicode offset slice integrity on first 50 chunks
    docs_by_id = {}
    with CORPUS_PATH.open("r", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            docs_by_id[d["document_id"]] = d

    for ch in chunks[:50]:
        doc = docs_by_id[ch.document_id]
        assert ch.text_sha256 == doc["text_sha256"]
        assert doc["text"][ch.offset_start : ch.offset_end] == ch.text


def test_task2_search_filters_and_citation_gate():
    from src.core.config import EVAL_QUERIES_PATH
    from src.retrieval.qa_grounding import derive_petition_question, generate_cited_answer
    from src.retrieval.search_engine import LegalSearchEngine

    engine = LegalSearchEngine.load()
    assert engine.meta["record_count"] == 244
    assert engine.meta["word_count"] == 1_000_000

    # Q09: null court/date must NOT exclude statutory_extract
    queries = {q["query_id"]: q for q in (json.loads(l) for l in EVAL_QUERIES_PATH.open())}
    q09 = queries["Q09"]
    q09_hits = engine.search_hybrid(
        q09["question"],
        top_k=5,
        court=q09.get("court"),
        decision_date_to=q09.get("decision_date_to"),
        document_type=q09.get("document_type"),
    )
    assert any(h.document_id == "statute-contract-extract" for h in q09_hits)

    # Non-null date filter must exclude decisions after decision_date_to
    q01 = queries["Q01"]
    q01_hits = engine.search_hybrid(
        q01["question"],
        top_k=10,
        court=q01.get("court"),
        decision_date_to=q01.get("decision_date_to"),
    )
    assert all(h.decision_date is not None and h.decision_date <= "2005-12-31" for h in q01_hits)

    # Dynamic Q10 + Hard Citation Gate + Abstention on empty/low-score hits
    pet = process_pdf_page(MATTER_A_DIR / "petition.pdf", 1, language="en")
    q10_text = derive_petition_question(pet.text)
    assert "no-dues" in q10_text.lower()
    q10_hits = engine.search_hybrid(q10_text, top_k=5, court="Supreme Court of India")
    ans = generate_cited_answer(q10_text, q10_hits)
    assert ans["citation_gate_passed"] is True
    assert ans["status"] == "grounded_answer"

    abstain = generate_cited_answer("completely unrelated xyzzy query", [], min_top_score=0.05)
    assert abstain["status"] == "insufficient_evidence"
    assert "Insufficient evidence" in abstain["answer_text"]


def test_task2_graph_rag_isolation_and_provenance():
    from src.retrieval.graph_rag import LegalKnowledgeGraph, select_graph_record_ids
    from src.retrieval.search_engine import LegalSearchEngine

    record_ids = select_graph_record_ids()
    assert 10 <= len(record_ids) <= 15
    assert all(not did.startswith("matter-") for did in record_ids)

    kg = LegalKnowledgeGraph.build(record_ids=record_ids)
    assert kg.graph.number_of_edges() > 0
    for _, _, data in kg.graph.edges(data=True):
        ev = data["evidence"]
        assert ev["supporting_text"]
        assert ev["offset_end"] > ev["offset_start"]
        assert "endorsement" in ev["stance_note"].lower()

    engine = LegalSearchEngine.load()
    base = engine.search_hybrid("Section 74 penalty compensation Contract Act", top_k=10, document_type="statutory_extract")
    exp = kg.expand_hits("Section 74 penalty compensation Contract Act", base, engine, document_type="statutory_extract")
    assert all(h.document_type == "statutory_extract" for h in exp["combined_hits"])


def test_task3_zero_leakage_and_dataset():
    from src.reranker.dataset_builder import assert_zero_leakage, load_task3_dataset

    rows = load_task3_dataset()
    assert len(rows) >= 60
    summary = assert_zero_leakage(rows)
    assert summary["leakage_checks_passed"] is True
    assert summary["distinct_questions"] >= 10
    assert summary["train_families"] >= 5
    assert summary["val_families"] >= 2


def test_task3_frozen_models_and_metrics():
    from src.core.config import ARTIFACTS_DIR

    m = json.loads((ARTIFACTS_DIR / "task3_metrics.json").read_text(encoding="utf-8"))
    assert "pointwise_bce" in m["public_eval_averages"]
    assert "pairwise_margin" in m["public_eval_averages"]
    assert m["validation_selected"]["preferred_config"] in {"pointwise_bce", "pairwise_margin"}
    for cfg_path in m["frozen_model_paths"].values():
        from pathlib import Path
        assert Path(cfg_path).exists()


def test_task4_account_comparison_and_claim_counterfactual():
    from src.core.config import ARTIFACTS_DIR, CLAIM_CHECKS_PATH
    from src.core.isolation import IsolationGuard
    from src.review.account_compare import extract_payment_account
    from src.review.claim_checker import check_claim

    pet_text = process_pdf_page(MATTER_A_DIR / "petition.pdf", 1, language="en").text
    v1_text = process_pdf_page(MATTER_A_DIR / "response_v1.pdf", 1, language="en").text
    v2_text = process_pdf_page(MATTER_A_DIR / "response_v2.pdf", 1, language="en").text

    pet = extract_payment_account(pet_text, "matter-a-petition", "v1", "sha", party_role="petitioner")
    v1 = extract_payment_account(v1_text, "matter-a-response", "v1", "sha", party_role="respondent")
    v2 = extract_payment_account(v2_text, "matter-a-response", "v2", "sha", party_role="respondent")

    assert pet["fields"]["payment_date"]["value"] == "missing"
    assert "80,000" in pet["fields"]["amount"]["value"]
    assert v1["fields"]["payment_date"]["value"] == "28 March 2026"
    assert v2["fields"]["payment_date"]["value"] == "30 March 2026"

    claims = {r["claim_id"]: r for r in (json.loads(l) for l in CLAIM_CHECKS_PATH.open())}
    guard = IsolationGuard("matter-a")
    c03 = check_claim(claims["C03"]["claim"], claims["C03"]["cited_evidence"], "matter-a", guard)
    c04 = check_claim(claims["C04"]["claim"], claims["C04"]["cited_evidence"], "matter-a", guard)
    c07 = check_claim(claims["C07"]["claim"], claims["C07"]["cited_evidence"], "matter-a", guard)
    assert c03["decision"] == "supported"
    assert c04["decision"] == "unsupported"
    assert c07["decision"] == "unsupported" and c07["permission_blocked"] is True


def test_task4_meeting_model_and_minutes():
    from src.core.config import ARTIFACTS_DIR, MEETING_DEV_PATH, MEETING_TRAIN_PATH

    train_files = {json.loads(l)["source_file"] for l in MEETING_TRAIN_PATH.open()}
    dev_files = {json.loads(l)["source_file"] for l in MEETING_DEV_PATH.open()}
    assert "data/meetings/client_a_meeting.txt" not in train_files
    assert "data/meetings/client_a_meeting.txt" not in dev_files

    mm = json.loads((ARTIFACTS_DIR / "task4_meeting_metrics.json").read_text(encoding="utf-8"))
    assert mm["fine_tuned"]["macro_f1"] > mm["initial_baseline"]["macro_f1"]
    assert len(mm["fine_tuned"]["per_class"]) == 12

    mins = json.loads((ARTIFACTS_DIR / "client_a_minutes.json").read_text(encoding="utf-8"))
    assert mins["matter_id"] == "matter-a"
    assert mins["total_spans"] > 0
