"""Chronological meeting state tracker generating source-linked Client A minutes."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

from src.core.config import ARTIFACTS_DIR, MEETING_EVAL_PATH, PROJECT_ROOT
from src.review.meeting_model import ContextualMeetingClassifier, load_label_schema, load_meeting_examples


DATE_OR_DEADLINE_RE = re.compile(
    r"\b(?:\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}|Monday|Tuesday|Wednesday|Thursday|Friday|Saturday|Sunday|tomorrow|next\s+week)\b",
    re.IGNORECASE,
)
CANCEL_OR_REVISE_RE = re.compile(
    r"\b(?:instead\s+of|cancel(?:led)?|supersed(?:e|ed|ing)|defer(?:red|ring)?|postpone[d]?|hold\s+off|on\s+hold|not\s+agreed\s+to|not\s+authorised|replace[d]?\s+by|drop(?:ped)?|scrap(?:ped)?|shelve[d]?|abort(?:ed)?|halt(?:ed)?|call\s+off|withdraw|do\s+not\s+file|abandon)\b",
    re.IGNORECASE,
)
OBJECTION_OR_WARNING_RE = re.compile(r"\b(?:hold\s+on|risks?|adverse\s+costs|without\s+proof)\b", re.IGNORECASE)


def apply_chronological_state_tracker(enriched: list[dict[str, Any]], role_key: str = "predicted_role") -> None:
    """Resolve revised/cancelled commitments chronologically without cancelling warnings or document-edit actions."""
    for idx, item in enumerate(enriched):
        role = item[role_key]
        if role not in {"DECISION", "RECOMMENDATION", "ACTION_ITEM"}:
            continue
        if not CANCEL_OR_REVISE_RE.search(item["text"]):
            continue
        # Document-editing actions (e.g. "I will revise the draft") do not cancel decisions unless explicit cancel verbs appear
        if role == "ACTION_ITEM" and not re.search(r"\b(?:cancel|drop(?:ped)?|scrap(?:ped)?|shelve[d]?|abort(?:ed)?|halt(?:ed)?|call\s+off|defer|withdraw|abandon|do\s+not\s+file)\b", item["text"], re.IGNORECASE):
            continue

        item_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", item["text"])}
        for prev_idx in range(idx - 1, -1, -1):
            prev = enriched[prev_idx]
            prev_role = prev[role_key]
            if prev_role not in {"DECISION", "ACTION_ITEM", "RECOMMENDATION"} or prev["status"] != "active":
                continue
            if OBJECTION_OR_WARNING_RE.search(prev["text"]):
                continue
            prev_words = {w.lower() for w in re.findall(r"[A-Za-z0-9]{4,}", prev["text"])}
            if len(item_words & prev_words) >= 2:
                prev["status"] = "rejected_or_deferred" if prev_role == "RECOMMENDATION" else "revised_or_cancelled"
                prev["superseded_by"] = item["span_id"]
                break


def _infer_owner(span_text: str, speaker: str) -> str:
    low = span_text.lower()
    if re.search(r"\b(?:i\s+will|i'll|i\s+am\s+going\s+to)\b", low):
        return speaker
    m_direct = re.match(r"^\s*([A-Z][a-z]+),\s+(?:please|kindly)\b", span_text)
    if m_direct:
        return m_direct.group(1)
    m = re.search(r"\b([A-Z][a-z]+)\s+(?:will|to|should)\s+", span_text)
    if m and m.group(1) not in {"We", "They", "This", "That", "It", "The"}:
        return m.group(1)
    return "not stated"


def _infer_deadline(span_text: str, next_spans: list[dict[str, Any]]) -> str:
    m = DATE_OR_DEADLINE_RE.search(span_text)
    if m:
        return m.group(0)
    for nxt in next_spans[:2]:
        if nxt["predicted_role"] == "DEADLINE":
            dm = DATE_OR_DEADLINE_RE.search(nxt["text"])
            return dm.group(0) if dm else nxt["text"].strip()
    return "not stated"


def generate_client_a_minutes(
    model_dir: Path | str = ARTIFACTS_DIR / "models" / "meeting_classifier",
    eval_jsonl: Path = MEETING_EVAL_PATH,
    out_path: Path = ARTIFACTS_DIR / "client_a_minutes.json",
) -> dict[str, Any]:
    """Run fine-tuned meeting classifier on Client A's transcript and resolve chronological state."""
    _, name_to_id, id_to_name = load_label_schema()
    eval_examples = load_meeting_examples(eval_jsonl, name_to_id, PROJECT_ROOT)
    client_a_examples = [ex for ex in eval_examples if "client_a_meeting.txt" in ex["source_file"]]
    if not client_a_examples:
        raise FileNotFoundError("client_a_meeting.txt spans not found in public_eval.jsonl")

    clf = ContextualMeetingClassifier(model_dir)
    pred_ids = clf.predict_batch(client_a_examples)

    enriched: list[dict[str, Any]] = []
    for ex, pid in zip(client_a_examples, pred_ids):
        enriched.append(
            {
                "span_id": ex["span_id"],
                "turn_id": ex["turn_id"],
                "speaker": ex["speaker"],
                "source_file": ex["source_file"],
                "offset_start": ex["offset_start"],
                "offset_end": ex["offset_end"],
                "text": ex["text"],
                "predicted_role": id_to_name[pid],
                "superseded_by": None,
                "status": "active",
            }
        )

    apply_chronological_state_tracker(enriched, role_key="predicted_role")

    buckets: dict[str, list[dict[str, Any]]] = {
        "material_statements": [],
        "legal_references_and_interpretations": [],
        "document_status": [],
        "decisions": [],
        "action_items": [],
        "risks": [],
        "scheduled_events_and_deadlines": [],
        "tentative_needs_signoff": [],
    }

    for idx, item in enumerate(enriched):
        role = item["predicted_role"]
        base_entry = {
            "span_id": item["span_id"],
            "speaker": item["speaker"],
            "text": item["text"],
            "source_file": item["source_file"],
            "offset_start": item["offset_start"],
            "offset_end": item["offset_end"],
            "role": role,
            "status": item["status"],
            "superseded_by": item["superseded_by"],
        }
        if role == "FACT":
            buckets["material_statements"].append(base_entry)
        elif role in {"LEGAL_REFERENCE", "LEGAL_INTERPRETATION"}:
            buckets["legal_references_and_interpretations"].append(base_entry)
        elif role == "DOCUMENT_STATUS":
            buckets["document_status"].append(base_entry)
        elif role == "DECISION":
            buckets["decisions"].append(base_entry)
        elif role == "ACTION_ITEM":
            owner = _infer_owner(item["text"], item["speaker"])
            deadline = _infer_deadline(item["text"], enriched[idx + 1 : idx + 3])
            buckets["action_items"].append({**base_entry, "owner": owner, "deadline": deadline})
        elif role == "RISK":
            buckets["risks"].append(base_entry)
        elif role in {"SCHEDULED_EVENT", "DEADLINE"}:
            buckets["scheduled_events_and_deadlines"].append(base_entry)
        elif role in {"RECOMMENDATION", "OPEN_QUESTION"}:
            buckets["tentative_needs_signoff"].append(base_entry)

    result = {
        "matter_id": "matter-a",
        "source_file": client_a_examples[0]["source_file"],
        "total_spans": len(enriched),
        "predicted_spans": enriched,
        "minutes": buckets,
        "revised_or_cancelled_count": sum(1 for x in enriched if x["status"] != "active"),
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(result, indent=2, ensure_ascii=False), encoding="utf-8")
    return result
