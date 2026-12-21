"""Named Entity Recognition (NER) for legal documents with precision/recall/F1 evaluation."""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any


@dataclass(frozen=True)
class EntitySpan:
    label: str  # AMOUNT | DATE | LAW_REF | ORG_OR_PARTY | INVOICE_OR_REF
    text: str
    start: int
    end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


ENTITY_PATTERNS: list[tuple[str, re.Pattern[str]]] = [
    (
        "AMOUNT",
        re.compile(r"(?:INR|Rs[.:]?|₹)\s*\d+(?:,\d+)*(?:\.\d+)?", re.IGNORECASE),
    ),
    (
        "DATE",
        re.compile(
            r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b|\b\d{1,2}/\d{1,2}/\d{4}\b|\b\d{4}-\d{2}-\d{2}\b",
            re.IGNORECASE,
        ),
    ),
    (
        "LAW_REF",
        re.compile(
            r"\b(?:Section|Sec\.?)\s+\d+[A-Za-z]?(?:\(\d+\))?(?:\s+of\s+the\s+[A-Za-z\s,]+?Act(?:,\s*\d{4})?)?|\bAct\s+\d+\s+of\s+\d{4}\b|\bIndian\s+Contract\s+Act(?:,\s*\d{4})?\b|\bArbitration\s+and\s+Conciliation\s+Act(?:,\s*\d{4})?\b|\bLimitation\s+Act(?:,\s*\d{4})?\b",
            re.IGNORECASE,
        ),
    ),
    (
        "INVOICE_OR_REF",
        re.compile(r"\b(?:INV-\d{4}-\d+|PO-\d{4}-\d+|TXN-[A-Z]+-\d+|A-CEDAR-\d+|NDC-\d{4}-\d+|[A-Z]{2,5}-[A-Z]{2,6}-\d{4}-\d+)\b"),
    ),
    (
        "ORG_OR_PARTY",
        re.compile(
            r"\b(?:Central|State)\s+Government\b|\b[A-Z][A-Za-z0-9&.\-]*(?:\s+[A-Z][A-Za-z0-9&.\-]*){0,4}\s+(?:Pvt\.?\s+Ltd\.?|Ltd\.?|LLP|Corporation|Bank|Associates|Enterprises|Contractors?)\b"
        ),
    ),
]


def extract_entities(text: str) -> list[EntitySpan]:
    """Extract non-overlapping named entities with exact zero-based character offsets."""
    candidates: list[EntitySpan] = []
    for label, pattern in ENTITY_PATTERNS:
        for m in pattern.finditer(text):
            candidates.append(
                EntitySpan(label=label, text=m.group(0), start=m.start(), end=m.end())
            )
    # Sort longest match first at each start position to avoid partial overlaps
    candidates.sort(key=lambda e: (e.start, -(e.end - e.start)))
    kept: list[EntitySpan] = []
    last_end = -1
    for ent in candidates:
        if ent.start >= last_end:
            kept.append(ent)
            last_end = ent.end
    return kept


def evaluate_entities(
    predicted: list[EntitySpan],
    gold: list[tuple[str, str]],
) -> dict[str, Any]:
    """Score exact (label, text) entity matches using precision, recall, and F1."""
    pred_set = {(e.label, e.text.strip()) for e in predicted}
    gold_set = {(lbl, txt.strip()) for lbl, txt in gold}
    tp = len(pred_set & gold_set)
    fp = len(pred_set - gold_set)
    fn = len(gold_set - pred_set)
    precision = tp / len(pred_set) if pred_set else 0.0
    recall = tp / len(gold_set) if gold_set else 0.0
    f1 = (2 * precision * recall / (precision + recall)) if (precision + recall) > 0 else 0.0
    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
        "f1": round(f1, 4),
        "missed": sorted(gold_set - pred_set),
        "extra": sorted(pred_set - gold_set),
    }
