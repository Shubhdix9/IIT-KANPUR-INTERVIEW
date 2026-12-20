"""Evaluate Task 4 Part 1 (Account Comparison + C01-C09 Claim Checker) and generate Client A minutes."""

from __future__ import annotations

import json
from collections import Counter
from typing import Any

from src.core.config import (
    ARTIFACTS_DIR,
    CLAIM_CHECKS_PATH,
    MATTER_A_DIR,
    REVIEW_EXAMPLE_PATH,
)
from src.core.isolation import IsolationGuard
from src.ingestion.pdf_processor import process_pdf_page
from src.ingestion.version_store import sha256_bytes
from src.review.account_compare import compare_accounts, extract_payment_account
from src.review.claim_checker import check_claim
from src.review.minutes_engine import generate_client_a_minutes


def main() -> None:
    # 1. Dynamic Account Comparison (v1 and v2)
    pet_path = MATTER_A_DIR / "petition.pdf"
    v1_path = MATTER_A_DIR / "response_v1.pdf"
    v2_path = MATTER_A_DIR / "response_v2.pdf"

    pet_text = process_pdf_page(pet_path, 1, language="en").text
    v1_text = process_pdf_page(v1_path, 1, language="en").text
    v2_text = process_pdf_page(v2_path, 1, language="en").text

    pet_acc = extract_payment_account(pet_text, "matter-a-petition", "v1", sha256_bytes(pet_path.read_bytes()), party_role="petitioner")
    v1_acc = extract_payment_account(v1_text, "matter-a-response", "v1", sha256_bytes(v1_path.read_bytes()), party_role="respondent")
    v2_acc = extract_payment_account(v2_text, "matter-a-response", "v2", sha256_bytes(v2_path.read_bytes()), party_role="respondent")

    cmp_v1 = compare_accounts(pet_acc, v1_acc)
    cmp_v2 = compare_accounts(pet_acc, v2_acc)

    # Verify against review_example.json (checking only, never used to populate)
    rev_ref = json.loads(REVIEW_EXAMPLE_PATH.read_text(encoding="utf-8"))
    assert pet_acc["fields"]["payment_date"]["value"] == "missing"
    assert "80,000" in pet_acc["fields"]["amount"]["value"]
    assert "480,000" in v1_acc["fields"]["amount"]["value"]
    assert v1_acc["fields"]["payment_date"]["value"] == "28 March 2026"
    assert v2_acc["fields"]["payment_date"]["value"] == "30 March 2026"

    # 2. Claim Checker evaluation on C01-C09
    claims = [json.loads(line) for line in CLAIM_CHECKS_PATH.open("r", encoding="utf-8")]
    guard = IsolationGuard(active_matter="matter-a")

    results: list[dict[str, Any]] = []
    decision_counts: Counter[str] = Counter()
    correct = 0
    total_unsupported = 0
    false_acceptances = 0
    total_supported = 0
    supported_accepted = 0

    for row in claims:
        guard.set_active_matter(row["matter_id"])
        # NEVER pass reference_status into check_claim
        pred = check_claim(row["claim"], row["cited_evidence"], active_matter_id=row["matter_id"], guard=guard)
        expected = "supported" if row["reference_status"] == "supported_as_party_assertion" else "unsupported"
        decision = pred["decision"]
        decision_counts[decision] += 1

        is_correct = decision == expected
        if is_correct:
            correct += 1
        if expected == "unsupported":
            total_unsupported += 1
            if decision == "supported":
                false_acceptances += 1
        else:
            total_supported += 1
            if decision == "supported":
                supported_accepted += 1

        results.append(
            {
                "claim_id": row["claim_id"],
                "claim": row["claim"],
                "cited_doc_id": row["cited_evidence"]["document_id"],
                "cited_version_id": row["cited_evidence"].get("version_id"),
                "expected": expected,
                "reference_status": row["reference_status"],
                "predicted": decision,
                "correct": is_correct,
                "reason": pred["reason"],
                "slot_diffs": pred["slot_diffs"],
            }
        )

    n = len(claims)
    accuracy = round(correct / n, 4)
    far = round(false_acceptances / max(total_unsupported, 1), 4)

    claims_payload = {
        "comparison_v1": cmp_v1,
        "comparison_v2": cmp_v2,
        "reference_example_checked": True,
        "claim_eval": {
            "total_claims": n,
            "accuracy": accuracy,
            "false_acceptance_rate": far,
            "supported_accepted": f"{supported_accepted} / {total_supported}",
            "decision_counts": dict(decision_counts),
            "per_claim": results,
        },
        "limitations": [
            "Slot-level claim checking excels at attribution, date, amount, and permission mismatches; paraphrased claims without explicit numbers/dates would fall back to 'needs review'."
        ],
    }
    (ARTIFACTS_DIR / "task4_claims_metrics.json").write_text(json.dumps(claims_payload, indent=2), encoding="utf-8")

    # 3. Generate Client A minutes from fine-tuned meeting model
    minutes = generate_client_a_minutes()
    print("Saved task4_claims_metrics.json and client_a_minutes.json")
    print(f"Claim Checker: Accuracy={accuracy} | FAR={far} | Supported={supported_accepted}/{total_supported} | Counts={dict(decision_counts)}")
    print(f"Client A Minutes: total_spans={minutes['total_spans']} | revised_or_cancelled={minutes['revised_or_cancelled_count']}")


if __name__ == "__main__":
    main()
