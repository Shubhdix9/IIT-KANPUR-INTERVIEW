"""Tests for Live Unseen Data Evaluator (scripts/predict_unseen.py) across all 4 modes."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path

from src.core.config import MATTER_A_DIR, RAW_PDFS_DIR
from src.ingestion.version_store import VersionStore
from scripts.predict_unseen import (
    evaluate_unseen_claims,
    evaluate_unseen_meeting,
    evaluate_unseen_pdf,
    evaluate_unseen_pdf_pair,
    evaluate_unseen_queries,
)


def test_unseen_mode1_pdf_and_corrupted_handling():
    store = VersionStore()
    res1 = evaluate_unseen_pdf(RAW_PDFS_DIR / "controlled_ocr_en_scan.pdf", page=1, language="en", force_ocr=True, session_store=store)
    assert res1["ok"] is True
    assert res1["method_used"] == "ocr"
    assert len(res1["entities"]) > 0

    # Duplicate check in same ephemeral store
    res2 = evaluate_unseen_pdf(RAW_PDFS_DIR / "controlled_ocr_en_scan.pdf", page=1, language="en", force_ocr=True, session_store=store)
    assert res2["duplicate_check"]["status"] == "duplicate_exact_bytes"

    # Corrupted PDF graceful error
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
        tmp.write(b"%PDF-1.4\nCORRUPTED_BYTES")
        tmp.flush()
        bad = evaluate_unseen_pdf(Path(tmp.name), page=1)
        assert bad["ok"] is False
        assert "error_type" in bad["error"]


def test_unseen_mode2_queries_and_auto_metrics():
    res = evaluate_unseen_queries(
        [
            {
                "query_id": "UQ1",
                "question": "What limit does Section 74 place on compensation for a contractual penalty?",
                "gold_doc_ids": ["sc-796c056cd27c4167"],
            },
            {
                "query_id": "UQ2",
                "question": "What is the tax rate on cryptocurrency in Mars?",
            },
        ],
        use_int8=False,
        use_graph=True,
    )
    assert res["ok"] is True
    assert res["count"] == 2
    assert res["auto_metrics"] is not None
    assert res["predictions"][1]["answer_status"] == "insufficient_evidence"


def test_unseen_mode3_pdf_pair_and_labeled_claims():
    cmp_res = evaluate_unseen_pdf_pair(MATTER_A_DIR / "petition.pdf", MATTER_A_DIR / "response_v1.pdf")
    assert cmp_res["ok"] is True
    assert cmp_res["comparison"]["has_disagreement"] is True

    claims_res = evaluate_unseen_claims(
        [
            {
                "claim_id": "C1",
                "claim": "Kaveri paid Rs. 4,00,000 on 5 March 2026.",
                "exact_text": "The Respondent remitted INR 400,000 on 05/03/2026.",
                "expected_verdict": "supported",
            },
            {
                "claim_id": "C2",
                "claim": "The Claimant waived its right on 20 February 2026.",
                "exact_text": "The Claimant explicitly did NOT waive its right on 20/02/2026.",
                "expected_verdict": "unsupported",
            },
        ]
    )
    assert claims_res["ok"] is True
    assert claims_res["auto_metrics"]["accuracy"] == 1.0
    assert claims_res["auto_metrics"]["false_acceptance_rate"] == 0.0


def test_unseen_mode4_meeting_raw_and_labeled_jsonl():
    raw_transcript = (
        "[00:00:10] Partner_Mehta: Let's plan to file Section 9 tomorrow.\n"
        "[00:00:25] Partner_Mehta: Cancel Section 9 for tomorrow — defer until bank letter arrives.\n"
        "[00:00:40] Associate_Rao: I will draft the Section 11 notice by Thursday 6 PM.\n"
        "[00:00:55] Senior_Counsel: Risk: a forged waiver could delay recovery.\n"
    )
    res_raw = evaluate_unseen_meeting(raw_transcript, is_jsonl=False)
    assert res_raw["ok"] is True
    assert res_raw["total_spans"] == 4
    assert len(res_raw["minutes"]["revised_or_cancelled"]) >= 1

    # Labeled JSONL auto Macro-F1 check
    labeled_jsonl = "\n".join(
        [
            json.dumps({"speaker": "Rao", "text": "I will send the notice by Friday.", "label": "ACTION_ITEM"}),
            json.dumps({"speaker": "Mehta", "text": "Decision: we will serve the Section 11 notice.", "label": "DECISION"}),
        ]
    )
    res_lbl = evaluate_unseen_meeting(labeled_jsonl, is_jsonl=True)
    assert res_lbl["ok"] is True
    assert res_lbl["auto_metrics"] is not None
    assert res_lbl["auto_metrics"]["labeled_spans"] == 2
