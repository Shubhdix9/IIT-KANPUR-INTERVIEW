"""Contextual 12-role legal meeting span classifier (DistilRoBERTa)."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.core.config import MEETING_LABELS_PATH, MEETING_MODEL_ID, PROJECT_ROOT


def load_label_schema(path: Path = MEETING_LABELS_PATH) -> tuple[list[str], dict[str, int], dict[int, str]]:
    data = json.loads(path.read_text(encoding="utf-8"))
    labels = sorted(data["labels"], key=lambda x: x["id"])
    names = [lbl["name"] for lbl in labels]
    name_to_id = {lbl["name"]: lbl["id"] for lbl in labels}
    id_to_name = {lbl["id"]: lbl["name"] for lbl in labels}
    return names, name_to_id, id_to_name


def _extract_surrounding_turns(full_text: str, offset_start: int, offset_end: int, window_chars: int = 240) -> tuple[str, str]:
    """Extract preceding and following transcript context around a span."""
    prev_raw = full_text[max(0, offset_start - window_chars) : offset_start].strip()
    next_raw = full_text[offset_end : min(len(full_text), offset_end + window_chars)].strip()
    prev_clean = re.sub(r"\s+", " ", prev_raw)[-180:]
    next_clean = re.sub(r"\s+", " ", next_raw)[:180]
    return prev_clean, next_clean


def format_span_with_context(
    speaker: str,
    span_text: str,
    prev_context: str,
    next_context: str,
    pos_bucket: str = "mid",
) -> tuple[str, str]:
    """Place position + speaker + target span FIRST so truncation never cuts off the span itself."""
    target_part = f"[POS:{pos_bucket}] [SPK:{speaker}] {span_text.strip()}"
    context_part = f"PREV: {prev_context or 'START'} | NEXT: {next_context or 'END'}"
    return target_part, context_part


def load_meeting_examples(
    jsonl_path: Path,
    name_to_id: dict[str, int],
    project_root: Path = PROJECT_ROOT,
) -> list[dict[str, Any]]:
    """Load meeting spans and pair each with surrounding transcript context and position bucket."""
    examples: list[dict[str, Any]] = []
    for line in jsonl_path.open("r", encoding="utf-8"):
        row = json.loads(line)
        src_path = project_root / row["source_file"]
        full_text = src_path.read_text(encoding="utf-8")
        spans = row["spans"]
        n_spans = max(len(spans), 1)
        for idx, sp in enumerate(spans):
            frac = idx / n_spans
            pos_bucket = "early" if frac < 0.33 else ("mid" if frac < 0.67 else "late")
            prev_ctx, next_ctx = _extract_surrounding_turns(full_text, sp["offset_start"], sp["offset_end"])
            t_a, t_b = format_span_with_context(sp["speaker"], sp["text"], prev_ctx, next_ctx, pos_bucket=pos_bucket)
            examples.append(
                {
                    "meeting_id": row["meeting_id"],
                    "source_file": row["source_file"],
                    "split": row["split"],
                    "span_id": sp["span_id"],
                    "turn_id": sp["turn_id"],
                    "speaker": sp["speaker"],
                    "offset_start": sp["offset_start"],
                    "offset_end": sp["offset_end"],
                    "text": sp["text"],
                    "prev_context": prev_ctx,
                    "next_context": next_ctx,
                    "input_a": t_a,
                    "input_b": t_b,
                    "label_name": sp["label"],
                    "label_id": name_to_id[sp["label"]],
                }
            )
    return examples


class ContextualMeetingClassifier:
    """Wrapper for initial or fine-tuned DistilBERT 12-role span classifier."""

    def __init__(self, model_dir_or_id: str | Path = MEETING_MODEL_ID, max_length: int = 192, seed: int = 42) -> None:
        torch.manual_seed(seed)
        self.model_path = str(model_dir_or_id)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path, num_labels=12)
        self.model.to("cpu")
        self.model.eval()

    @torch.no_grad()
    def predict_batch(self, examples: list[dict[str, Any]], batch_size: int = 32) -> list[int]:
        preds: list[int] = []
        for i in range(0, len(examples), batch_size):
            batch = examples[i : i + batch_size]
            enc = self.tokenizer(
                [b["input_a"] for b in batch],
                [b["input_b"] for b in batch],
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            logits = self.model(**enc).logits
            preds.extend(int(x) for x in torch.argmax(logits, dim=-1).tolist())
        return preds
