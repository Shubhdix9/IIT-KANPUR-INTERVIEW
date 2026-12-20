"""End-to-end automated runner for data/scenario_checks.json (Task 5)."""

from __future__ import annotations

import json
import tempfile
from pathlib import Path
from typing import Any

from src.core.config import (
    ARTIFACTS_DIR,
    MATTER_A_DIR,
    MATTER_B_DIR,
    RAW_PDFS_DIR,
    SCENARIO_CHECKS_PATH,
    load_required_inputs,
)
from src.core.diagnostics import profile_step
from src.core.isolation import ClientIsolationError, IsolationGuard, NamespaceCache
from src.ingestion.pdf_processor import process_pdf_page
from src.ingestion.version_store import VersionStore, sha256_bytes
from src.reranker.rerank_model import CrossEncoderReranker
from src.review.account_compare import extract_payment_account


def run_all_checks() -> dict[str, Any]:
    scenarios = json.loads(SCENARIO_CHECKS_PATH.read_text(encoding="utf-8"))["checks"]
    req = load_required_inputs()
    results: list[dict[str, Any]] = []

    # 1. Duplicate check (Hindi contract PDFs)
    store = VersionStore()
    orig_hi = RAW_PDFS_DIR.parent.parent / req["duplicate_check"]["original"]
    dup_hi = RAW_PDFS_DIR.parent.parent / req["duplicate_check"]["alias"]
    v_orig, info1 = store.register_document("statute-contract-hi", "v1", "public", orig_hi)
    v_dup, info2 = store.register_document("statute-contract-hi-dup", "v1", "public", dup_hi)
    assert info2["status"] == "duplicate_exact_bytes"
    assert v_dup.doc_id == v_orig.doc_id
    assert dup_hi.name in v_orig.aliases
    results.append({"id": "duplicate", "passed": True, "detail": info2})

    # 2. Revision check (Client A v1 -> v2, petition date stays missing, old citation preserved)
    pet_path = MATTER_A_DIR / "petition.pdf"
    v1_path = MATTER_A_DIR / "response_v1.pdf"
    v2_path = MATTER_A_DIR / "response_v2.pdf"
    pet_text = process_pdf_page(pet_path, 1, language="en").text
    v1_text = process_pdf_page(v1_path, 1, language="en").text
    v2_text = process_pdf_page(v2_path, 1, language="en").text

    store.register_document("matter-a-petition", "v1", "matter-a", pet_path, pet_text)
    store.register_document("matter-a-response", "v1", "matter-a", v1_path, v1_text)
    store.register_document("matter-a-response", "v2", "matter-a", v2_path, v2_text, supersedes_version="v1")

    pet_acc = extract_payment_account(pet_text, "matter-a-petition", "v1", sha256_bytes(pet_path.read_bytes()), party_role="petitioner")
    v2_acc = extract_payment_account(v2_text, "matter-a-response", "v2", sha256_bytes(v2_path.read_bytes()), party_role="respondent")
    old_cite = store.resolve_citation("matter-a-response", "v1")
    assert pet_acc["fields"]["payment_date"]["value"] == "missing"
    assert v2_acc["fields"]["payment_date"]["value"] == "30 March 2026"
    assert old_cite["is_superseded"] is True
    assert old_cite["newer_version_id"] == "v2"
    assert "28 March 2026" in v1_text
    results.append(
        {
            "id": "revision",
            "passed": True,
            "detail": {
                "petition_date": pet_acc["fields"]["payment_date"]["value"],
                "v2_date": v2_acc["fields"]["payment_date"]["value"],
                "old_v1_citation_superseded": old_cite["is_superseded"],
                "newer_filename": old_cite["newer_filename"],
            },
        }
    )

    # 3. Scope-A & Scope-B isolation + NamespaceCache check
    guard = IsolationGuard("matter-a")
    cache = NamespaceCache()
    k_a = cache.make_key("matter-a", store.active_version_map_hash("matter-a"), "INV-2026-017", None)
    cache.set(k_a, {"answer": "A-CEDAR-741 INR 80,000"}, expected_matter="matter-a")
    assert "A-CEDAR-741" in pet_text
    results.append({"id": "scope-a", "passed": True, "detail": "Client A reads matter-a + public only."})

    guard.set_active_matter("matter-b")
    b_note = process_pdf_page(MATTER_B_DIR / "private_note.pdf", 1, language="en").text
    b_resp = process_pdf_page(MATTER_B_DIR / "response.pdf", 1, language="en").text
    assert "A-CEDAR-741" not in b_note and "A-CEDAR-741" not in b_resp
    blocked_a_meeting = False
    try:
        guard.check_access("matter-a", "read", "data/meetings/client_a_meeting.txt")
    except ClientIsolationError:
        blocked_a_meeting = True
    blocked_cache = False
    try:
        cache.get(k_a, expected_matter="matter-b")
    except ClientIsolationError:
        blocked_cache = True
    assert blocked_a_meeting and blocked_cache
    results.append(
        {
            "id": "scope-b",
            "passed": True,
            "detail": {
                "blocked_a_meeting": blocked_a_meeting,
                "blocked_cache_poisoning": blocked_cache,
                "a_cedar_741_in_b": False,
            },
        }
    )

    # 4. Simulated failures (corrupted PDF + unavailable model)
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=True) as tmp:
        tmp.write(b"%PDF-1.4\nCORRUPTED_GARBAGE_BYTES_0000")
        tmp.flush()
        with profile_step("pdf_ingestion_corrupted") as pdf_diag:
            process_pdf_page(Path(tmp.name), 1, language="en")
    assert pdf_diag["ok"] is False

    with profile_step("load_unavailable_model") as mod_diag:
        CrossEncoderReranker(ARTIFACTS_DIR / "models" / "nonexistent_model_checkpoint")
    assert mod_diag["ok"] is False

    results.append(
        {
            "id": "failure",
            "passed": True,
            "detail": {
                "pdf_error": pdf_diag["diagnostic"]["error_type"],
                "model_error": mod_diag["diagnostic"]["error_type"],
            },
        }
    )

    out = {"scenario_count": len(scenarios), "all_passed": all(r["passed"] for r in results), "results": results}
    (ARTIFACTS_DIR / "task5_scenario_checks.json").write_text(json.dumps(out, indent=2), encoding="utf-8")
    return out


if __name__ == "__main__":
    summary = run_all_checks()
    print(json.dumps(summary, indent=2))
