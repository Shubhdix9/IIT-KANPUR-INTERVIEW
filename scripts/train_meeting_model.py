"""Train and evaluate the 12-role contextual legal meeting classifier (DistilBERT)."""

from __future__ import annotations

import json
import random
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.core.config import (
    ARTIFACTS_DIR,
    MEETING_DEV_PATH,
    MEETING_EVAL_PATH,
    MEETING_MODEL_ID,
    MEETING_TRAIN_PATH,
)
from src.review.meeting_model import (
    ContextualMeetingClassifier,
    load_label_schema,
    load_meeting_examples,
)


MEETING_MODEL_DIR = ARTIFACTS_DIR / "models" / "meeting_classifier"
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def compute_macro_and_per_class(
    y_true: list[int],
    y_pred: list[int],
    label_names: list[str],
) -> dict[str, Any]:
    """Compute pooled Macro-F1 (0.0 for undefined F1) and per-class P/R/F1/counts in fixed 0..11 order."""
    per_class: list[dict[str, Any]] = []
    f1_sum = 0.0
    for cid, cname in enumerate(label_names):
        tp = sum(1 for t, p in zip(y_true, y_pred) if t == cid and p == cid)
        fp = sum(1 for t, p in zip(y_true, y_pred) if t != cid and p == cid)
        fn = sum(1 for t, p in zip(y_true, y_pred) if t == cid and p != cid)
        ref_count = tp + fn
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1_sum += f1
        per_class.append(
            {
                "label_id": cid,
                "label_name": cname,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
                "reference_count": ref_count,
                "tp": tp,
                "fp": fp,
                "fn": fn,
            }
        )
    macro_f1 = round(f1_sum / len(label_names), 4)
    acc = round(sum(1 for t, p in zip(y_true, y_pred) if t == p) / max(len(y_true), 1), 4)
    return {"macro_f1": macro_f1, "accuracy": acc, "per_class": per_class}


def train_one_run(
    train_examples: list[dict[str, Any]],
    dev_examples: list[dict[str, Any]],
    label_names: list[str],
    use_class_weights: bool = False,
    epochs: int = 4,
    lr: float = 3e-5,
    batch_size: int = 16,
    max_length: int = 192,
) -> tuple[AutoModelForSequenceClassification, AutoTokenizer, float, list[dict[str, Any]]]:
    set_seed(SEED)
    tokenizer = AutoTokenizer.from_pretrained(MEETING_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(MEETING_MODEL_ID, num_labels=12)
    model.to("cpu")

    if use_class_weights:
        counts = Counter(ex["label_id"] for ex in train_examples)
        total = len(train_examples)
        weights = torch.tensor(
            [np.sqrt(total / (12.0 * max(counts.get(i, 1), 1))) for i in range(12)],
            dtype=torch.float32,
        )
        loss_fn = nn.CrossEntropyLoss(weight=weights)
    else:
        loss_fn = nn.CrossEntropyLoss()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    steps_per_ep = max(1, (len(train_examples) + batch_size - 1) // batch_size)
    total_steps = steps_per_ep * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.10 * total_steps)), num_training_steps=total_steps
    )
    y_dev = [ex["label_id"] for ex in dev_examples]
    logs: list[dict[str, Any]] = []

    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.perf_counter()
        shuffled = list(train_examples)
        random.shuffle(shuffled)
        total_loss = 0.0
        steps = 0
        for i in range(0, len(shuffled), batch_size):
            batch = shuffled[i : i + batch_size]
            enc = tokenizer(
                [b["input_a"] for b in batch],
                [b["input_b"] for b in batch],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            labels = torch.tensor([b["label_id"] for b in batch], dtype=torch.long)
            optimizer.zero_grad()
            logits = model(**enc).logits
            loss = loss_fn(logits, labels)
            loss.backward()
            optimizer.step()
            scheduler.step()
            total_loss += float(loss.item())
            steps += 1

        # Eval on dev
        model.eval()
        dev_preds: list[int] = []
        with torch.no_grad():
            for i in range(0, len(dev_examples), 32):
                b = dev_examples[i : i + 32]
                enc = tokenizer(
                    [x["input_a"] for x in b],
                    [x["input_b"] for x in b],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                dev_preds.extend(int(x) for x in torch.argmax(model(**enc).logits, dim=-1).tolist())

        dev_metrics = compute_macro_and_per_class(y_dev, dev_preds, label_names)
        logs.append(
            {
                "epoch": ep,
                "train_loss": round(total_loss / max(steps, 1), 4),
                "dev_macro_f1": dev_metrics["macro_f1"],
                "dev_accuracy": dev_metrics["accuracy"],
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        )
        print(f"  [class_weights={use_class_weights}] ep={ep} loss={logs[-1]['train_loss']} dev_macro_f1={logs[-1]['dev_macro_f1']}")

    final_dev_f1 = logs[-1]["dev_macro_f1"]
    return model, tokenizer, final_dev_f1, logs


def main() -> None:
    label_names, name_to_id, id_to_name = load_label_schema()
    train_examples = load_meeting_examples(MEETING_TRAIN_PATH, name_to_id)
    dev_examples = load_meeting_examples(MEETING_DEV_PATH, name_to_id)
    eval_examples = load_meeting_examples(MEETING_EVAL_PATH, name_to_id)

    # Leakage guard: client_a_meeting.txt must ONLY be in public_eval
    assert not any("client_a_meeting" in ex["source_file"] for ex in train_examples), "Client A leaked into train!"
    assert not any("client_a_meeting" in ex["source_file"] for ex in dev_examples), "Client A leaked into dev!"
    assert any("client_a_meeting" in ex["source_file"] for ex in eval_examples), "Client A missing from public_eval!"

    y_eval = [ex["label_id"] for ex in eval_examples]

    # 1. Initial baseline (freshly initialized 12-label head on distilbert-base-uncased, seed=42)
    init_clf = ContextualMeetingClassifier(MEETING_MODEL_ID, seed=SEED)
    init_preds = init_clf.predict_batch(eval_examples)
    init_metrics = compute_macro_and_per_class(y_eval, init_preds, label_names)
    print(f"Initial Baseline public_eval Macro-F1: {init_metrics['macro_f1']}")

    # 2. Tune on dev.jsonl ONLY (lr in [3e-5, 5e-5], epochs=5, unweighted vs inverse-sqrt class weights)
    trials = []
    best_bundle = None
    best_dev_f1 = -1.0
    for lr_val in (3e-5, 5e-5):
        for cw in (False, True):
            model, tok, dev_f1, logs = train_one_run(
                train_examples, dev_examples, label_names, use_class_weights=cw, epochs=5, lr=lr_val
            )
            trials.append({"lr": lr_val, "use_class_weights": cw, "dev_macro_f1": dev_f1, "logs": logs})
            if dev_f1 > best_dev_f1:
                best_dev_f1 = dev_f1
                best_bundle = (model, tok, cw, lr_val)

    assert best_bundle is not None
    best_model, best_tok, best_cw, best_lr = best_bundle
    MEETING_MODEL_DIR.mkdir(parents=True, exist_ok=True)
    best_model.save_pretrained(MEETING_MODEL_DIR)
    best_tok.save_pretrained(MEETING_MODEL_DIR)

    # 3. Evaluate fine-tuned model on the exact same 10 public_eval meetings
    ft_clf = ContextualMeetingClassifier(MEETING_MODEL_DIR, seed=SEED)
    ft_preds = ft_clf.predict_batch(eval_examples)
    ft_metrics = compute_macro_and_per_class(y_eval, ft_preds, label_names)
    print(f"Fine-Tuned public_eval Macro-F1: {ft_metrics['macro_f1']} (best_cw={best_cw})")

    # Save per-span predictions
    pred_path = ARTIFACTS_DIR / "task4_meeting_predictions.jsonl"
    with pred_path.open("w", encoding="utf-8") as fh:
        for ex, ip, fp in zip(eval_examples, init_preds, ft_preds):
            fh.write(
                json.dumps(
                    {
                        "meeting_id": ex["meeting_id"],
                        "source_file": ex["source_file"],
                        "span_id": ex["span_id"],
                        "speaker": ex["speaker"],
                        "text": ex["text"],
                        "true_label": ex["label_name"],
                        "initial_pred": id_to_name[ip],
                        "finetuned_pred": id_to_name[fp],
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )

    # Find a concrete context-sensitive example where fine-tuned predicted correctly vs initial
    ctx_example = next(
        (
            {
                "meeting_id": ex["meeting_id"],
                "span_id": ex["span_id"],
                "text": ex["text"],
                "prev_context": ex["prev_context"],
                "next_context": ex["next_context"],
                "true_label": ex["label_name"],
                "initial_pred": id_to_name[ip],
                "finetuned_pred": id_to_name[fp],
            }
            for ex, ip, fp in zip(eval_examples, init_preds, ft_preds)
            if fp == ex["label_id"] and ip != ex["label_id"] and ex["label_name"] in {"DECISION", "ACTION_ITEM", "DEADLINE", "RISK"}
        ),
        None,
    )

    metrics_payload = {
        "backbone": MEETING_MODEL_ID,
        "split_counts": {
            "train_spans": len(train_examples),
            "dev_spans": len(dev_examples),
            "public_eval_spans": len(eval_examples),
        },
        "dev_tuning_trials": trials,
        "selected_setting": {"lr": best_lr, "use_class_weights": best_cw, "dev_macro_f1": best_dev_f1},
        "initial_baseline": init_metrics,
        "fine_tuned": ft_metrics,
        "context_disambiguation_example": ctx_example,
        "limitations": [
            "Truncating context at 192 tokens prioritizes the target span and immediate ±180-char turns; long-range coreferences across distant turns are not visible to the classifier.",
            "Rarer classes (e.g., SCHEDULED_EVENT, RISK) have fewer training spans than FACT/DECISION, which can cause lower recall on borderline phrasings.",
        ],
    }
    (ARTIFACTS_DIR / "task4_meeting_metrics.json").write_text(
        json.dumps(metrics_payload, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print("Saved", ARTIFACTS_DIR / "task4_meeting_metrics.json")


if __name__ == "__main__":
    main()
