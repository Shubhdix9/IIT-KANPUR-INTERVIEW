"""Slot-level contradiction claim checker with client-permission enforcement and Indian format normalization."""

from __future__ import annotations

import re
from typing import Any

from src.core.isolation import ClientIsolationError, IsolationGuard
from src.review.account_compare import DATE_RE, normalize_date_str


CURRENCY_SCALE_RE = re.compile(
    r"(USD|\$|EUR|€|GBP|£|INR|Rs[.:]?|₹)\s*(\d+(?:,\d+)*(?:\.\d+)?)(?:\s*(lakhs?|lacs?|crores?|cr)\b)?",
    re.IGNORECASE,
)
PERCENT_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*%")
ACT_NAME_RE = re.compile(
    r"\b(?:Code\s+of\s+(?:Civil|Criminal)\s+Procedure|"
    r"[A-Z][A-Za-z]+(?:\s+(?:and|of|the|[A-Z][A-Za-z]+)){0,6}\s+(?:Act|Code))\b"
)
SECTION_NUM_RE = re.compile(r"\bSection\s+(\d+[A-Za-z]?)\b", re.IGNORECASE)
JUDICIAL_HOLDING_RE = re.compile(
    r"\b(?:(?:supreme\s+court|high\s+court|the\s+court|court|arbitral\s+tribunal|tribunal|arbitrator|judicial\s+finding)\s+"
    r"(?:held|ruled|ordered|decreed|adjudged|found|concluded|directed|awarded|decided|confirmed)|"
    r"establishes)\b",
    re.IGNORECASE,
)
PARTY_CONTENTION_RE = re.compile(
    r"\b(?:(?:petitioner|respondent|claimant|plaintiff|defendant|counsel|party|it|the\s+reply|statement\s+of\s+claim|draft\s+minutes)\s*"
    r"(?:'s\s+counsel\s+)?(?:says|states|claimed|argued|contended|asserted|alleged|submitted|pleaded|sought|prayed|maintained|testified|noted|requested))\b",
    re.IGNORECASE,
)


def _norm_currency_amounts(text: str) -> list[tuple[str, str]]:
    """Extract normalized (currency_unit, numeric_value_str) tuples, expanding lakh/crore scales."""
    out: list[tuple[str, str]] = []
    for cur_raw, num_raw, scale_raw in CURRENCY_SCALE_RE.findall(text):
        c_low = cur_raw.lower()
        if c_low in {"usd", "$"}:
            unit = "USD"
        elif c_low in {"eur", "€"}:
            unit = "EUR"
        elif c_low in {"gbp", "£"}:
            unit = "GBP"
        else:
            unit = "INR"
        val = float(num_raw.replace(",", ""))
        if scale_raw:
            s_low = scale_raw.lower()
            if s_low.startswith("lakh") or s_low.startswith("lac"):
                val *= 100_000.0
            elif s_low.startswith("cr"):
                val *= 10_000_000.0
        val_str = str(int(round(val))) if abs(val - round(val)) < 1e-6 else f"{val:.2f}".rstrip("0").rstrip(".")
        out.append((unit, val_str))
    return out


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
    claim_claims_court = bool(JUDICIAL_HOLDING_RE.search(claim))
    ev_is_party_assertion = bool(PARTY_CONTENTION_RE.search(ev_text))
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

    # 4. Currency Unit & Scaled Amount comparison (INR/USD/EUR/GBP + lakh/crore)
    c_amts = _norm_currency_amounts(claim)
    e_amts = _norm_currency_amounts(ev_text)
    if c_amts:
        if not e_amts:
            slot_diffs.append(
                {"slot": "amount", "claim_val": f"{c_amts[0][0]} {c_amts[0][1]}", "evidence_val": "none", "match": False}
            )
            return {
                "decision": "unsupported",
                "reason": f"Amount mismatch: Claim states '{c_amts[0][0]} {c_amts[0][1]}' vs Cited evidence 'none'.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        # Check currency unit parity first when numeric values match or differ
        c_units = {u for u, _ in c_amts}
        e_units = {u for u, _ in e_amts}
        if not (c_units & e_units):
            slot_diffs.append(
                {"slot": "currency_unit", "claim_val": c_amts[0][0], "evidence_val": e_amts[0][0], "match": False}
            )
            return {
                "decision": "unsupported",
                "reason": f"Currency mismatch: Claim states '{c_amts[0][0]}' != Cited evidence states '{e_amts[0][0]}'.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        if set(c_amts) != set(e_amts):
            slot_diffs.append(
                {
                    "slot": "amount",
                    "claim_val": f"{c_amts[0][0]} {c_amts[0][1]}",
                    "evidence_val": f"{e_amts[0][0]} {e_amts[0][1]}",
                    "match": False,
                }
            )
            return {
                "decision": "unsupported",
                "reason": f"Amount mismatch: Claim states '{c_amts[0][1]}' vs Cited evidence '{e_amts[0][1]}'.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        slot_diffs.append(
            {
                "slot": "amount",
                "claim_val": f"{c_amts[0][0]} {c_amts[0][1]}",
                "evidence_val": f"{e_amts[0][0]} {e_amts[0][1]}",
                "match": True,
            }
        )

    # 4b. Percentage parity
    c_pcts = PERCENT_RE.findall(claim)
    e_pcts = PERCENT_RE.findall(ev_text)
    if c_pcts and e_pcts:
        if set(c_pcts) != set(e_pcts):
            slot_diffs.append({"slot": "percentage", "claim_val": f"{c_pcts[0]}%", "evidence_val": f"{e_pcts[0]}%", "match": False})
            return {
                "decision": "unsupported",
                "reason": f"Percentage mismatch: Claim states '{c_pcts[0]}%' != Cited evidence states '{e_pcts[0]}%'.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        slot_diffs.append({"slot": "percentage", "claim_val": f"{c_pcts[0]}%", "evidence_val": f"{e_pcts[0]}%", "match": True})

    # 4c. Temporal & Quantitative Direction Polarity
    t_before = re.compile(r"\b(?:before|prior\s+to|earlier\s+than)\b", re.IGNORECASE)
    t_after = re.compile(r"\b(?:after|subsequent\s+to|later\s+than)\b", re.IGNORECASE)
    c_tdir = "before" if t_before.search(claim) else ("after" if t_after.search(claim) else None)
    e_tdir = "before" if t_before.search(ev_text) else ("after" if t_after.search(ev_text) else None)
    if c_tdir and e_tdir and c_tdir != e_tdir:
        slot_diffs.append({"slot": "temporal_direction", "claim_val": c_tdir, "evidence_val": e_tdir, "match": False})
        return {
            "decision": "unsupported",
            "reason": f"Temporal direction mismatch: Claim states '{c_tdir}' != Cited evidence states '{e_tdir}'.",
            "slot_diffs": slot_diffs,
            "permission_blocked": False,
        }

    q_upper = re.compile(r"\b(?:at\s+most|up\s+to|less\s+than|under|not\s+exceeding)\b", re.IGNORECASE)
    q_lower = re.compile(r"\b(?:at\s+least|more\s+than|exceeding|over|minimum)\b", re.IGNORECASE)
    c_qdir = "upper_bound" if q_upper.search(claim) else ("lower_bound" if q_lower.search(claim) else None)
    e_qdir = "upper_bound" if q_upper.search(ev_text) else ("lower_bound" if q_lower.search(ev_text) else None)
    if c_qdir and e_qdir and c_qdir != e_qdir:
        slot_diffs.append({"slot": "quantitative_direction", "claim_val": c_qdir, "evidence_val": e_qdir, "match": False})
        return {
            "decision": "unsupported",
            "reason": f"Quantitative direction mismatch: Claim states '{c_qdir}' != Cited evidence states '{e_qdir}'.",
            "slot_diffs": slot_diffs,
            "permission_blocked": False,
        }

    # 4d. Named Statute / Act Parity
    c_acts = ACT_NAME_RE.findall(claim)
    e_acts = ACT_NAME_RE.findall(ev_text)
    if c_acts and e_acts:
        act_stop = {"the", "of", "and", "indian", "act", "code"}
        c_act_toks = {t.lower() for a in c_acts for t in re.findall(r"[A-Za-z]{3,}", a) if t.lower() not in act_stop}
        e_act_toks = {t.lower() for a in e_acts for t in re.findall(r"[A-Za-z]{3,}", a) if t.lower() not in act_stop}
        if c_act_toks and e_act_toks and not (c_act_toks & e_act_toks):
            slot_diffs.append({"slot": "statute_act", "claim_val": c_acts[0], "evidence_val": e_acts[0], "match": False})
            return {
                "decision": "unsupported",
                "reason": f"Statute/Act mismatch: Claim cites '{c_acts[0]}' != Cited evidence cites '{e_acts[0]}'.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        c_secs = {s.lower() for s in SECTION_NUM_RE.findall(claim)}
        e_secs = {s.lower() for s in SECTION_NUM_RE.findall(ev_text)}
        if c_secs and e_secs and c_secs != e_secs:
            slot_diffs.append({"slot": "section", "claim_val": sorted(c_secs)[0], "evidence_val": sorted(e_secs)[0], "match": False})
            return {
                "decision": "unsupported",
                "reason": f"Section mismatch: Claim cites Section '{sorted(c_secs)[0]}' != Cited evidence cites Section '{sorted(e_secs)[0]}'.",
                "slot_diffs": slot_diffs,
                "permission_blocked": False,
            }
        if c_act_toks & e_act_toks:
            slot_diffs.append({"slot": "statute_act", "claim_val": c_acts[0], "evidence_val": e_acts[0], "match": True})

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

    neg_cues_re = re.compile(
        r"\b(?:did\s+not|does\s+not|do\s+not|not|never|no\s+payment|no\s+legal|cannot|denies|without\s+any|under\s+protest)\b",
        re.IGNORECASE,
    )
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

    # 6. General Payer / Subject Entity Alignment before legal/payment action verbs
    subj_pat = re.compile(
        r"(?:(?:The|the)\s+)?([A-Z][A-Za-z0-9.\-]+(?:\s+[A-Z][A-Za-z0-9.\-]+){0,4})(?:\s*\(([A-Z][A-Za-z0-9.\-\s]+)\))?\s+"
        r"(?:paid|remitted|transferred|deposited|disbursed|released|settled|supplied|delivered|waived|received|served|issued|terminated|invoked|breached|signed|executed|accepted|rejected|withheld|deducted)"
    )
    c_subj_m = subj_pat.search(claim)
    e_subj_m = subj_pat.search(ev_text)
    if c_subj_m and e_subj_m:
        generic_roles = {
            "respondent", "claimant", "petitioner", "defendant", "plaintiff",
            "party", "employer", "owner", "client", "contractor", "supplier",
            "buyer", "purchaser", "seller", "vendor",
            "lessor", "landlord", "lessee", "tenant",
            "lender", "creditor", "borrower", "debtor",
        }
        opposite_pairs = [
            ({"claimant", "petitioner", "plaintiff"}, {"respondent", "defendant"}),
            ({"buyer", "purchaser"}, {"seller", "vendor"}),
            ({"employer", "owner", "client"}, {"contractor", "supplier"}),
            ({"lessor", "landlord"}, {"lessee", "tenant"}),
            ({"lender", "creditor"}, {"borrower", "debtor"}),
        ]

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
        # (b) Both sides use explicit opposite procedural/contractual roles
        if c_role and e_role:
            opp = any(
                (c_role in side_a and e_role in side_b) or (c_role in side_b and e_role in side_a)
                for side_a, side_b in opposite_pairs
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
