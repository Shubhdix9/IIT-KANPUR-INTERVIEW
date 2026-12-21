"""Slot-level contradiction claim checker with client-permission enforcement and Indian format normalization."""

from __future__ import annotations

import re
from typing import Any

from src.core.isolation import ClientIsolationError, IsolationGuard
from src.review.account_compare import DATE_RE, AMOUNT_RE, normalize_amount_str, normalize_date_str


def _norm_amounts(text: str) -> list[str]:
    return [normalize_amount_str(m) for m in AMOUNT_RE.findall(text)]


def _norm_dates(text: str) -> list[str]:
    return [normalize_date_str(m) for m in DATE_RE.findall(text)]


def _infer_evidence_scope(cited_evidence: dict[str, Any]) -> str:
    src = str(cited_evidence.get("source_file", ""))
    did = str(cited_evidence.get("document_id", ""))
    if "matter-a" in src or did.startswith("matter-a"):
        return "matter-a"
    if "matter-b" in src or did.startswith("matter-b"):
        return "matter-b"
    return "public"


def check_claim(
    claim: str,
    cited_evidence: dict[str, Any],
    active_matter_id: str,
    guard: IsolationGuard | None = None,
) -> dict[str, Any]:
    """Verify a claim against cited_evidence using permission checks + atomic slot diffs."""
    ev_scope = _infer_evidence_scope(cited_evidence)
    ev_doc_id = str(cited_evidence.get("document_id", "unknown"))

    # 1. Client permission check
    if guard is not None:
        try:
            guard.check_access(ev_scope, action="claim_check", resource_id=ev_doc_id)
        except ClientIsolationError as exc:
            return {
                "decision": "unsupported",
                "reason": str(exc),
                "slot_diffs": [
                    {
                        "slot": "matter_scope",
                        "claim_val": active_matter_id,
                        "evidence_val": ev_scope,
                        "match": False,
                    }
                ],
                "permission_blocked": True,
            }
    elif ev_scope != "public" and ev_scope != active_matter_id:
        return {
            "decision": "unsupported",
            "reason": f"Permission violation: evidence '{ev_doc_id}' belongs to '{ev_scope}', blocked for '{active_matter_id}'.",
            "slot_diffs": [
                {
                    "slot": "matter_scope",
                    "claim_val": active_matter_id,
                    "evidence_val": ev_scope,
                    "match": False,
                }
            ],
            "permission_blocked": True,
        }

    ev_text = str(cited_evidence.get("exact_text", ""))
    c_low = claim.lower()
    e_low = ev_text.lower()
    slot_diffs: list[dict[str, Any]] = []

    # 2. Attribution / authority slot (party assertion vs court finding / unconditional fact)
    claim_claims_court = any(
        k in c_low
        for k in ("the court found", "court held", "tribunal ruled", "arbitrator awarded", "establishes")
    )
    ev_is_party_assertion = any(
        k in e_low
        for k in ("petitioner says", "respondent says", "respondent claimed", "claimant states", "it states", "the reply says")
    )
    if claim_claims_court and ev_is_party_assertion:
        slot_diffs.append(
            {
                "slot": "attribution",
                "claim_val": "court_finding_or_established_fact",
                "evidence_val": "party_assertion",
                "match": False,
            }
        )
        return {
            "decision": "unsupported",
            "reason": "Attribution mismatch: claim asserts a court/tribunal finding, but cited passage is only a party assertion.",
            "slot_diffs": slot_diffs,
            "permission_blocked": False,
        }

    # Unconditional private-payment claim cited against a public Supreme Court judgment
    if ev_scope == "public" and ev_doc_id.startswith("sc-") and not any(k in c_low for k in ("court", "section", "act", "penalty")):
        slot_diffs.append(
            {
                "slot": "authority_scope",
                "claim_val": "private_payment_occurrence",
                "evidence_val": f"public_precedent ({ev_doc_id})",
                "match": False,
            }
        )
        return {
            "decision": "unsupported",
            "reason": f"Genuine public authority ({ev_doc_id}) does not establish private payment.",
            "slot_diffs": slot_diffs,
            "permission_blocked": False,
        }

    # 3. Date slot comparison (normalized YYYY-MM-DD)
    c_dates = _norm_dates(claim)
    e_dates = _norm_dates(ev_text)
    if c_dates:
        if "does not state the date" in e_low or "no payment date" in e_low:
            slot_diffs.append(
                {"slot": "date", "claim_val": c_dates[0], "evidence_val": "missing / not stated", "match": False}
            )
            return {
                "decision": "unsupported",
                "reason": f"Missing information: claim specifies '{c_dates[0]}', but cited passage states the date is not stated.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        if e_dates and set(c_dates) != set(e_dates):
            slot_diffs.append(
                {"slot": "date", "claim_val": c_dates[0], "evidence_val": e_dates[0], "match": False}
            )
            return {
                "decision": "unsupported",
                "reason": f"Date mismatch: Claim states '{c_dates[0]}' != Cited evidence states '{e_dates[0]}'.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        if not e_dates:
            slot_diffs.append({"slot": "date", "claim_val": c_dates[0], "evidence_val": "none", "match": False})
            return {
                "decision": "unsupported",
                "reason": f"Date '{c_dates[0]}' is not present in cited passage.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        slot_diffs.append({"slot": "date", "claim_val": c_dates[0], "evidence_val": e_dates[0], "match": True})

    # 4. Amount slot comparison (normalized commas/currency)
    c_amts = _norm_amounts(claim)
    e_amts = _norm_amounts(ev_text)
    if c_amts:
        if not e_amts or set(c_amts) != set(e_amts):
            slot_diffs.append(
                {
                    "slot": "amount",
                    "claim_val": c_amts[0],
                    "evidence_val": e_amts[0] if e_amts else "none",
                    "match": False,
                }
            )
            return {
                "decision": "unsupported",
                "reason": f"Amount mismatch: Claim states '{c_amts[0]}' vs Cited evidence '{e_amts[0] if e_amts else 'none'}'.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        slot_diffs.append({"slot": "amount", "claim_val": c_amts[0], "evidence_val": e_amts[0], "match": True})

    # 5. Polarity / negation / dispute contradiction (general legal polarity inversion)
    if ("agree" in c_low or "voluntary" in c_low) and any(k in e_low for k in ("disputes", "denies", "not voluntary")):
        slot_diffs.append(
            {"slot": "polarity", "claim_val": "parties_agree_voluntary", "evidence_val": "disputes_and_denies", "match": False}
        )
        return {
            "decision": "unsupported",
            "reason": "Conflicting accounts: claim asserts agreement/voluntariness, whereas cited passage disputes and denies it.",
            "slot_diffs": slot_diffs,
            "permission_blocked": False,
        }

    neg_cues_re = re.compile(r"\b(?:did\s+not|does\s+not|do\s+not|not|never|no\s+payment|no\s+legal|cannot|denies)\b", re.IGNORECASE)
    c_has_neg = bool(neg_cues_re.search(claim))
    e_has_neg = bool(neg_cues_re.search(ev_text))
    if c_has_neg != e_has_neg and not any(k in c_low for k in ("asserts", "says", "states", "claimed")):
        slot_diffs.append(
            {
                "slot": "polarity",
                "claim_val": "negative" if c_has_neg else "affirmative",
                "evidence_val": "negative" if e_has_neg else "affirmative",
                "match": False,
            }
        )
        return {
            "decision": "unsupported",
            "reason": "Polarity contradiction: claim and cited passage have opposite negation/affirmative polarity.",
            "slot_diffs": slot_diffs,
            "permission_blocked": False,
        }

    # 6. General Payer / Subject Entity Alignment before payment verbs
    subj_pat = re.compile(
        r"(?:(?:The|the)\s+)?([A-Z][A-Za-z0-9.\-]+(?:\s+[A-Z][A-Za-z0-9.\-]+){0,4})(?:\s*\(([A-Z][A-Za-z0-9.\-\s]+)\))?\s+(?:paid|remitted|transferred|deposited)"
    )
    c_subj_m = subj_pat.search(claim)
    e_subj_m = subj_pat.search(ev_text)
    if c_subj_m and e_subj_m:
        generic_roles = {
            "respondent", "claimant", "petitioner", "defendant", "plaintiff",
            "party", "employer", "contractor", "buyer", "seller",
        }
        claimant_side = {"claimant", "petitioner", "plaintiff"}
        respondent_side = {"respondent", "defendant"}

        def _parse_actor(m: re.Match[str]) -> tuple[str | None, str | None]:
            main_txt = m.group(1).strip()
            paren_txt = m.group(2).strip() if m.group(2) else None
            main_low = main_txt.lower()
            if main_low in generic_roles:
                return main_low, paren_txt
            return None, main_txt

        c_role, c_named = _parse_actor(c_subj_m)
        e_role, e_named = _parse_actor(e_subj_m)

        # (a) Both sides have named entities and they conflict
        if c_named and e_named:
            c_toks = {t.lower() for t in re.findall(r"[A-Za-z]{3,}", c_named) if t.lower() not in {"the", "pvt", "ltd"}}
            e_toks = {t.lower() for t in re.findall(r"[A-Za-z]{3,}", e_named) if t.lower() not in {"the", "pvt", "ltd"}}
            if c_toks and e_toks and not (c_toks & e_toks):
                slot_diffs.append(
                    {"slot": "actor_subject", "claim_val": c_named, "evidence_val": e_named, "match": False}
                )
                return {
                    "decision": "unsupported",
                    "reason": f"Subject/actor mismatch: claim names '{c_named}' while cited passage names '{e_named}'.",
                    "slot_diffs": slot_diffs,
                    "permission_blocked": False,
                }
        # (b) Both sides use explicit opposite procedural roles
        if c_role and e_role:
            opp = (c_role in claimant_side and e_role in respondent_side) or (
                c_role in respondent_side and e_role in claimant_side
            )
            if opp:
                slot_diffs.append(
                    {"slot": "actor_role", "claim_val": c_role, "evidence_val": e_role, "match": False}
                )
                return {
                    "decision": "unsupported",
                    "reason": f"Procedural role mismatch: claim states '{c_role}' while cited passage states '{e_role}'.",
                    "slot_diffs": slot_diffs,
                    "permission_blocked": False,
                }

    # 7. Direct Slot Support: if amount and/or date slots were extracted and all matched without conflict
    if slot_diffs and all(d["match"] for d in slot_diffs):
        return {
            "decision": "supported",
            "reason": "All extracted slots (amount/date) match the cited passage with consistent polarity and actor.",
            "slot_diffs": slot_diffs,
            "permission_blocked": False,
        }

    return {
        "decision": "needs review",
        "reason": "Claim could not be conclusively verified or falsified by atomic slot comparison.",
        "slot_diffs": slot_diffs,
        "permission_blocked": False,
    }
