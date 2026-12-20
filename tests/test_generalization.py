"""Viva-proof generalization tests on unseen synthetic Indian legal documents, formats, and out-of-corpus queries."""

from __future__ import annotations

from src.core.isolation import IsolationGuard
from src.retrieval.qa_grounding import generate_cited_answer
from src.retrieval.search_engine import LegalSearchEngine
from src.review.account_compare import compare_accounts, extract_payment_account
from src.review.claim_checker import check_claim


def test_unseen_indian_currency_and_date_formats():
    pet_text = (
        "Invoice INV-2026-999 was issued on 01/02/2026 and due on 15/02/2026. "
        "The petitioner says it received only Rs. 1,25,000 and no payment date was recorded."
    )
    rep_text = (
        "The respondent says the invoice was settled in full. "
        "It states that ₹ 4,80,000 was paid on March 28, 2026."
    )
    pet = extract_payment_account(pet_text, "unseen-pet", "v1", "sha1", party_role="petitioner")
    rep = extract_payment_account(rep_text, "unseen-rep", "v1", "sha2", party_role="respondent")

    assert pet["fields"]["payment_status"]["value"] == "partially_paid"
    assert pet["fields"]["amount"]["value"] == "Rs. 1,25,000"
    assert pet["fields"]["payment_date"]["value"] == "missing"

    assert rep["fields"]["payment_status"]["value"] == "fully_paid"
    assert rep["fields"]["amount"]["value"] == "₹ 4,80,000"
    assert rep["fields"]["payment_date"]["value"] == "March 28, 2026"

    cmp_res = compare_accounts(pet, rep)
    assert cmp_res["has_disagreement"] is True


def test_unseen_matching_amounts_and_dates_across_formats():
    pet_text = "The petitioner says it received ₹ 50,000 on 28/03/2026."
    rep_text = "The respondent says INR 50,000 was paid on March 28, 2026."
    pet = extract_payment_account(pet_text, "p1", "v1", "s1", party_role="petitioner")
    rep = extract_payment_account(rep_text, "r1", "v1", "s2", party_role="respondent")
    cmp_res = compare_accounts(pet, rep)
    rows = {r["field"]: r["status"] for r in cmp_res["rows"]}
    assert rows["amount"] == "match"
    assert rows["payment_date"] == "match"


def test_unseen_unpaid_and_denial_claim_checks():
    guard = IsolationGuard("matter-a")

    # 1. Negation contradiction ("no payment was made")
    res1 = check_claim(
        "The respondent says INR 50,000 was paid on 28/03/2026.",
        {"document_id": "matter-a-reply", "source_file": "data/matters/matter-a/x.pdf", "exact_text": "The respondent denies receiving any funds and states no payment was made."},
        "matter-a",
        guard,
    )
    assert res1["decision"] == "unsupported"

    # 2. Party-attribution swap ("tribunal ruled" vs "respondent claimed")
    res2 = check_claim(
        "The tribunal ruled that INR 1,25,000 was paid on 28 March 2026.",
        {"document_id": "matter-a-reply", "source_file": "data/matters/matter-a/x.pdf", "exact_text": "The respondent claimed that Rs. 1,25,000 was paid on 28/03/2026."},
        "matter-a",
        guard,
    )
    assert res2["decision"] == "unsupported"

    # 3. Cross-format supported party assertion (Rs. 1,25,000 == INR 125,000; 28/03/2026 == March 28, 2026)
    res3 = check_claim(
        "The respondent claimed that INR 125,000 was paid on March 28, 2026.",
        {"document_id": "matter-a-reply", "source_file": "data/matters/matter-a/x.pdf", "exact_text": "The respondent claimed that Rs. 1,25,000 was paid on 28/03/2026."},
        "matter-a",
        guard,
    )
    assert res3["decision"] == "supported"

    # 4. Date format mismatch (28/03/2026 != March 30, 2026)
    res4 = check_claim(
        "The reply states INR 125,000 was paid on 28/03/2026.",
        {"document_id": "matter-a-reply", "source_file": "data/matters/matter-a/x.pdf", "exact_text": "The reply states Rs. 1,25,000 was paid on March 30, 2026."},
        "matter-a",
        guard,
    )
    assert res4["decision"] == "unsupported"

    # 5. Amount mismatch (Rs. 50,000 != ₹ 500,000)
    res5 = check_claim(
        "The petitioner says Rs. 500,000 was received.",
        {"document_id": "matter-a-pet", "source_file": "data/matters/matter-a/p.pdf", "exact_text": "The petitioner says ₹ 50,000 was received."},
        "matter-a",
        guard,
    )
    assert res5["decision"] == "unsupported"

    # 6. Cross-client block from matter-b -> matter-a
    res6 = check_claim(
        "The note says INR 50,000 was paid.",
        {"document_id": "matter-a-note", "source_file": "data/matters/matter-a/note.pdf", "exact_text": "The note says INR 50,000 was paid."},
        "matter-b",
        IsolationGuard("matter-b"),
    )
    assert res6["decision"] == "unsupported" and res6["permission_blocked"] is True

    # 7. Ambiguous statement without amount/date -> needs review
    res7 = check_claim(
        "The parties discussed an extension of time.",
        {"document_id": "matter-a-note", "source_file": "data/matters/matter-a/note.pdf", "exact_text": "An extension was mentioned."},
        "matter-a",
        guard,
    )
    assert res7["decision"] == "needs review"


def test_out_of_corpus_query_refusal():
    engine = LegalSearchEngine.load()
    q = "What is the tax rate on cryptocurrency in Mars?"
    hits = engine.search_hybrid(q, top_k=5)
    ans = generate_cited_answer(q, hits)
    assert ans["status"] == "insufficient_evidence"
    assert "Insufficient evidence" in ans["answer_text"]
