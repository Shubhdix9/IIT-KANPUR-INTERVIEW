"""Dynamic payment account extraction and side-by-side comparison across unseen Indian legal formats."""

from __future__ import annotations

import re
from datetime import datetime
from typing import Any


AMOUNT_RE = re.compile(r"(?:INR|Rs\.?|₹)\s*\d+(?:,\d+)*(?:\.\d+)?", re.IGNORECASE)
DATE_RE = re.compile(
    r"\b(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}"
    r"|(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{1,2},\s*\d{4}"
    r"|\d{1,2}/\d{1,2}/\d{4}"
    r"|\d{4}-\d{2}-\d{2})\b",
    re.IGNORECASE,
)


def normalize_date_str(raw: str) -> str:
    """Normalize diverse date formats to YYYY-MM-DD when parseable, else lowercase."""
    s = raw.strip()
    for fmt in ("%d %B %Y", "%B %d, %Y", "%B %d,%Y", "%d/%m/%Y", "%Y-%m-%d"):
        try:
            return datetime.strptime(s, fmt).strftime("%Y-%m-%d")
        except ValueError:
            continue
    return s.lower()


def normalize_amount_str(raw: str) -> str:
    """Normalize currency amount digits (e.g., 'Rs. 1,25,000' -> '125000')."""
    m = re.search(r"[\d,]+(?:\.\d+)?", raw)
    return m.group(0).replace(",", "") if m else raw.strip().lower()


def _sentences_with_offsets(text: str) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    # Do not split on abbreviations like Rs., No., Sec., Pvt., Ltd. or numbered list prefixes P1., R2.
    sent_pat = re.compile(r"(?:[^.!?]|(?<=\bRs)\.|(?<=\bNo)\.|(?<=\bSec)\.|(?<=\bPvt)\.|(?<=\bLtd)\.|(?<=\b[PR]\d)\.)+[.!?]?", re.IGNORECASE)
    for m in sent_pat.finditer(text):
        raw = m.group(0)
        s = raw.strip()
        if not s:
            continue
        l_pad = len(raw) - len(raw.lstrip())
        start = m.start() + l_pad
        end = start + len(s)
        out.append((s, start, end))
    return out


def extract_payment_account(
    text: str,
    document_id: str,
    version_id: str,
    sha256: str,
    page: int = 1,
    party_role: str = "petitioner",
) -> dict[str, Any]:
    """Dynamically extract payment_status, amount, and payment_date with exact source offsets."""
    sents = _sentences_with_offsets(text)
    attribution = (
        "Petitioner assertion (not a court finding)"
        if party_role == "petitioner"
        else "Respondent assertion (not a court finding)"
    )

    status_val = "unknown"
    status_src: dict[str, Any] | None = None
    amount_val = "missing"
    amount_src: dict[str, Any] | None = None

    for sent, s_start, s_end in sents:
        low = sent.lower()
        is_payment_sent = any(
            k in low
            for k in (
                "received",
                "paid",
                "remitted",
                "disbursed",
                "released",
                "settled",
                "credited",
                "agreed to pay",
                "remains due",
                "unpaid principal balance",
                "deducted",
                "forfeited",
                "disputed",
                "no payment was made",
                "denies receiving",
                "completed in full",
                "settled in full",
                "remains unpaid",
            )
        )
        if is_payment_sent:
            if any(k in low for k in ("no payment was made", "denies receiving", "nothing was paid")):
                status_val = "unpaid"
                status_src = {"offset_start": s_start, "offset_end": s_end, "sentence": sent}
            elif any(k in low for k in ("completed in full", "fully paid", "settled in full", "paid in full")):
                status_val = "fully_paid"
                status_src = {"offset_start": s_start, "offset_end": s_end, "sentence": sent}
            elif any(k in low for k in ("received only", "remains unpaid", "partially", "remains due", "unpaid principal", "partial")):
                status_val = "partially_paid"
                status_src = {"offset_start": s_start, "offset_end": s_end, "sentence": sent}
            elif any(k in low for k in ("deducted", "forfeited", "disputed")) and status_val == "unknown":
                status_val = "disputed"
                status_src = {"offset_start": s_start, "offset_end": s_end, "sentence": sent}

            amt_m = AMOUNT_RE.search(sent)
            is_actual_payment = any(
                k in low for k in ("received", "paid on", "was paid", "paid rs", "paid ₹", "paid inr", "remitted", "milestone sum", "advance", "disbursed")
            )
            is_contract_val = any(k in low for k in ("contract price", "contract value", "agreed to pay", "invoice is for"))
            if amt_m and is_actual_payment and not is_contract_val:
                if amount_val == "missing":
                    amount_val = amt_m.group(0).rstrip(",/- ")
                    amount_src = {"offset_start": s_start, "offset_end": s_end, "sentence": sent}
            elif amt_m and amount_val == "missing" and is_actual_payment:
                amount_val = amt_m.group(0).rstrip(",/- ")
                amount_src = {"offset_start": s_start, "offset_end": s_end, "sentence": sent}

    date_val = "missing"
    date_src: dict[str, Any] | None = None
    for sent, s_start, s_end in sents:
        low = sent.lower()
        if "does not state the date" in low or "no payment date" in low:
            date_val = "missing"
            date_src = {"offset_start": s_start, "offset_end": s_end, "sentence": sent}
            break
        has_pay_verb = any(k in low for k in ("paid", "received", "remitted", "transferred", "settled", "disbursed"))
        if has_pay_verb and "due on" not in low and "issued on" not in low and "dated" not in low:
            dm = DATE_RE.search(sent)
            if dm:
                date_val = re.sub(r"\s+", " ", dm.group(0)).strip()
                date_src = {"offset_start": s_start, "offset_end": s_end, "sentence": sent}
                break

    return {
        "document_id": document_id,
        "version_id": version_id,
        "sha256": sha256,
        "page": page,
        "speaker_attribution": attribution,
        "fields": {
            "payment_status": {"value": status_val, "source": status_src},
            "amount": {"value": amount_val, "source": amount_src},
            "payment_date": {"value": date_val, "source": date_src},
        },
    }


def compare_accounts(petition_acc: dict[str, Any], reply_acc: dict[str, Any]) -> dict[str, Any]:
    """Compare extracted payment fields side-by-side and flag disagreements."""
    comparisons: list[dict[str, Any]] = []
    disagreements: list[str] = []

    for field in ("payment_status", "amount", "payment_date"):
        p_entry = petition_acc["fields"][field]
        r_entry = reply_acc["fields"][field]
        p_val = p_entry["value"]
        r_val = r_entry["value"]

        if p_val == "missing" or r_val == "missing":
            status = "missing_in_one_account"
            disagreements.append(f"{field}: petition={p_val} vs reply={r_val}")
        else:
            if field == "amount":
                same = normalize_amount_str(p_val) == normalize_amount_str(r_val)
            elif field == "payment_date":
                same = normalize_date_str(p_val) == normalize_date_str(r_val)
            else:
                same = p_val.lower() == r_val.lower()

            if not same:
                status = "conflict"
                disagreements.append(f"{field}: petition={p_val} vs reply={r_val}")
            else:
                status = "match"

        comparisons.append(
            {
                "field": field,
                "petition_value": p_val,
                "petition_source": p_entry["source"],
                "reply_value": r_val,
                "reply_source": r_entry["source"],
                "status": status,
            }
        )

    return {
        "petition_doc": {
            "document_id": petition_acc["document_id"],
            "version_id": petition_acc["version_id"],
            "attribution": petition_acc["speaker_attribution"],
        },
        "reply_doc": {
            "document_id": reply_acc["document_id"],
            "version_id": reply_acc["version_id"],
            "attribution": reply_acc["speaker_attribution"],
        },
        "rows": comparisons,
        "disagreements": disagreements,
        "has_disagreement": len(disagreements) > 0,
    }
