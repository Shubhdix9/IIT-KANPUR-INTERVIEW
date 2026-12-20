"""Train Cross-Encoder Reranker + 1 Controlled Ablation (Pointwise BCE vs Pairwise Margin) and evaluate Q01-Q10."""

from __future__ import annotations

import json
import random
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn as nn
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_linear_schedule_with_warmup

from src.core.config import (
    ARTIFACTS_DIR,
    EVAL_QUERIES_PATH,
    EVAL_REFS_PATH,
    MATTER_A_DIR,
    RERANKER_MODEL_ID,
)
from src.ingestion.pdf_processor import process_pdf_page
from src.reranker.dataset_builder import assert_zero_leakage, load_task3_dataset
from src.reranker.rerank_model import CrossEncoderReranker
from src.retrieval.qa_grounding import derive_petition_question
from src.retrieval.search_engine import LegalSearchEngine
from scripts.eval_task2 import passage_matches_reference, score_top5


MODELS_DIR = ARTIFACTS_DIR / "models"
SEED = 42


def set_seed(seed: int = SEED) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def eval_validation_mrr5(
    model: AutoModelForSequenceClassification,
    tokenizer: AutoTokenizer,
    val_rows: list[dict[str, Any]],
    max_length: int = 256,
) -> float:
    """Compute average MRR@5 across held-out validation questions."""
    model.eval()
    by_q: dict[str, list[dict[str, Any]]] = defaultdict(list)
    for r in val_rows:
        by_q[r["question_id"]].append(r)

    mrrs: list[float] = []
    with torch.no_grad():
        for qid, q_rows in sorted(by_q.items()):
            q_text = q_rows[0]["question"]
            enc = tokenizer(
                [q_text] * len(q_rows),
                [r["passage"] for r in q_rows],
                padding=True,
                truncation=True,
                max_length=max_length,
                return_tensors="pt",
            )
            scores = model(**enc).logits.squeeze(-1).tolist()
            if isinstance(scores, float):
                scores = [scores]
            ranked = sorted(zip(q_rows, scores), key=lambda x: x[1], reverse=True)[:5]
            rr = 0.0
            for rank, (row, _) in enumerate(ranked, start=1):
                if int(row["label"]) == 1:
                    rr = 1.0 / rank
                    break
            mrrs.append(rr)
    return round(sum(mrrs) / max(len(mrrs), 1), 4)


def train_reranker_config(
    config_name: str,  # "pointwise_bce" | "pairwise_margin"
    train_rows: list[dict[str, Any]],
    epochs: int = 3,
    lr: float = 1.5e-5,
    max_length: int = 320,
    seed: int = SEED,
) -> tuple[AutoModelForSequenceClassification, AutoTokenizer, list[dict[str, Any]]]:
    """Train one reranker configuration on CPU with gentle lr + 10% linear warmup."""
    set_seed(seed)
    tokenizer = AutoTokenizer.from_pretrained(RERANKER_MODEL_ID)
    model = AutoModelForSequenceClassification.from_pretrained(RERANKER_MODEL_ID, num_labels=1)
    model.to("cpu")
    model.train()

    optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
    bce_loss_fn = nn.BCEWithLogitsLoss()
    margin_loss_fn = nn.MarginRankingLoss(margin=1.0)

    by_q: dict[str, dict[str, list[dict[str, Any]]]] = defaultdict(lambda: {"pos": [], "neg": []})
    for r in train_rows:
        if int(r["label"]) == 1:
            by_q[r["question_id"]]["pos"].append(r)
        else:
            by_q[r["question_id"]]["neg"].append(r)

    pairwise_triples: list[tuple[str, str, str]] = []
    for qid, grp in sorted(by_q.items()):
        for p in grp["pos"]:
            for n in grp["neg"]:
                pairwise_triples.append((p["question"], p["passage"], n["passage"]))

    batch_size = 8
    steps_per_ep = (
        max(1, (len(train_rows) + batch_size - 1) // batch_size)
        if config_name == "pointwise_bce"
        else max(1, (len(pairwise_triples) + batch_size - 1) // batch_size)
    )
    total_steps = steps_per_ep * epochs
    scheduler = get_linear_schedule_with_warmup(
        optimizer, num_warmup_steps=max(1, int(0.10 * total_steps)), num_training_steps=total_steps
    )

    logs: list[dict[str, Any]] = []
    for ep in range(1, epochs + 1):
        t0 = time.perf_counter()
        total_loss = 0.0
        steps = 0

        if config_name == "pointwise_bce":
            shuffled = list(train_rows)
            random.shuffle(shuffled)
            batch_size = 8
            for i in range(0, len(shuffled), batch_size):
                batch = shuffled[i : i + batch_size]
                enc = tokenizer(
                    [b["question"] for b in batch],
                    [b["passage"] for b in batch],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                labels = torch.tensor([float(b["label"]) for b in batch], dtype=torch.float32)
                optimizer.zero_grad()
                logits = model(**enc).logits.squeeze(-1)
                loss = bce_loss_fn(logits, labels)
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += float(loss.item())
                steps += 1
        elif config_name == "pairwise_margin":
            shuffled = list(pairwise_triples)
            random.shuffle(shuffled)
            batch_size = 8
            for i in range(0, len(shuffled), batch_size):
                batch = shuffled[i : i + batch_size]
                enc_pos = tokenizer(
                    [b[0] for b in batch],
                    [b[1] for b in batch],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                enc_neg = tokenizer(
                    [b[0] for b in batch],
                    [b[2] for b in batch],
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                    return_tensors="pt",
                )
                optimizer.zero_grad()
                s_pos = model(**enc_pos).logits.squeeze(-1)
                s_neg = model(**enc_neg).logits.squeeze(-1)
                target = torch.ones_like(s_pos)
                loss = margin_loss_fn(s_pos, s_neg, target)
                loss.backward()
                optimizer.step()
                scheduler.step()
                total_loss += float(loss.item())
                steps += 1
        else:
            raise ValueError(f"Unknown config_name: {config_name}")

        logs.append(
            {
                "epoch": ep,
                "avg_loss": round(total_loss / max(steps, 1), 4),
                "elapsed_s": round(time.perf_counter() - t0, 2),
            }
        )

    return model, tokenizer, logs


def main() -> None:
    rows = load_task3_dataset()
    leak_info = assert_zero_leakage(rows)
    train_rows = [r for r in rows if r["split"] == "train"]
    val_rows = [r for r in rows if r["split"] == "val"]

    # Step 1: Validation selection strictly on held-out val families (never touch Q01-Q10)
    ablation_trials: list[dict[str, Any]] = []
    for cfg in ("pointwise_bce", "pairwise_margin"):
        for ep in (2, 3, 4):
            model, tok, logs = train_reranker_config(cfg, train_rows, epochs=ep)
            val_mrr5 = eval_validation_mrr5(model, tok, val_rows, max_length=320)
            ablation_trials.append(
                {
                    "config": cfg,
                    "epochs": ep,
                    "val_mrr_at_5": val_mrr5,
                    "train_logs": logs,
                }
            )
            print(f"[Val] config={cfg} epochs={ep} -> val_MRR@5={val_mrr5}")

    # Pick preferred configuration & epoch by validation MRR@5 (tie-break: pairwise_margin, then lower epochs)
    best_trial = max(
        ablation_trials,
        key=lambda t: (t["val_mrr_at_5"], 1 if t["config"] == "pairwise_margin" else 0, -t["epochs"]),
    )
    chosen_epochs = best_trial["epochs"]
    preferred_config = best_trial["config"]

    # Step 2 & 3: Retrain BOTH configs on ALL checked pairs (train + val) with chosen_epochs, then FREEZE
    frozen_dirs: dict[str, Path] = {}
    retrain_logs: dict[str, Any] = {}
    for cfg in ("pointwise_bce", "pairwise_margin"):
        model, tok, logs = train_reranker_config(cfg, rows, epochs=chosen_epochs)
        save_dir = MODELS_DIR / f"reranker_{cfg}"
        save_dir.mkdir(parents=True, exist_ok=True)
        model.save_pretrained(save_dir)
        tok.save_pretrained(save_dir)
        frozen_dirs[cfg] = save_dir
        retrain_logs[cfg] = logs

    # Step 4: Public Evaluation on ONE fixed top-20 Hybrid candidate pool per Q01-Q10
    engine = LegalSearchEngine.load()
    queries = [json.loads(line) for line in EVAL_QUERIES_PATH.open("r", encoding="utf-8")]
    refs_map = {
        r["query_id"]: r["relevant_passages"]
        for r in (json.loads(line) for line in EVAL_REFS_PATH.open("r", encoding="utf-8"))
    }
    pet_res = process_pdf_page(MATTER_A_DIR / "petition.pdf", 1, language="en")
    q10_derived = derive_petition_question(pet_res.text)

    rerankers = {
        cfg: CrossEncoderReranker(frozen_dirs[cfg], max_length=320) for cfg in ("pointwise_bce", "pairwise_margin")
    }

    eval_rows: dict[str, list[dict[str, Any]]] = {
        "hybrid": [],
        "pointwise_bce": [],
        "pairwise_margin": [],
    }
    rank_deltas: list[dict[str, Any]] = []

    for q in queries:
        qid = q["query_id"]
        q_text = q10_derived if q["input_type"] == "petition" else q["question"]
        pool = engine.search_hybrid(
            q_text,
            top_k=20,
            court=q.get("court"),
            decision_date_to=q.get("decision_date_to"),
            document_type=q.get("document_type"),
        )
        hybrid_scores = score_top5(pool, refs_map[qid])
        eval_rows["hybrid"].append({"query_id": qid, **hybrid_scores})

        # Track original rank of first matching positive passage in the top-20 pool
        orig_pos_rank = next(
            (idx + 1 for idx, h in enumerate(pool) if any(passage_matches_reference(h, ref) for ref in refs_map[qid])),
            None,
        )

        for cfg in ("pointwise_bce", "pairwise_margin"):
            reranked_items = rerankers[cfg].rerank_hits(q_text, pool, method_label=f"hybrid+{cfg}")
            r_hits = [item["hit"] for item in reranked_items]
            r_scores = score_top5(r_hits, refs_map[qid])
            eval_rows[cfg].append({"query_id": qid, **r_scores})

            if cfg == preferred_config:
                new_pos_rank = next(
                    (
                        idx + 1
                        for idx, h in enumerate(r_hits)
                        if any(passage_matches_reference(h, ref) for ref in refs_map[qid])
                    ),
                    None,
                )
                rank_deltas.append(
                    {
                        "query_id": qid,
                        "pool_size": len(pool),
                        "orig_positive_rank_in_pool": orig_pos_rank,
                        "reranked_positive_rank": new_pos_rank,
                        "positive_rank_delta": (
                            (orig_pos_rank - new_pos_rank)
                            if (orig_pos_rank is not None and new_pos_rank is not None)
                            else None
                        ),
                        "top3_movements": [
                            {
                                "chunk_id": item["hit"].chunk_id,
                                "document_id": item["hit"].document_id,
                                "orig_rank": item["original_rank"],
                                "new_rank": item["reranked_rank"],
                                "delta": item["rank_delta"],
                                "score": item["rerank_score"],
                            }
                            for item in reranked_items[:3]
                        ],
                    }
                )

    averages: dict[str, dict[str, float]] = {}
    for key, rlist in eval_rows.items():
        n = len(rlist)
        averages[key] = {
            "avg_passage_recall_at_5": round(sum(r["passage_recall_at_5"] for r in rlist) / n, 4),
            "avg_passage_mrr_at_5": round(sum(r["passage_mrr_at_5"] for r in rlist) / n, 4),
            "avg_doc_recall_at_5": round(sum(r["doc_recall_at_5"] for r in rlist) / n, 4),
            "avg_doc_mrr_at_5": round(sum(r["doc_mrr_at_5"] for r in rlist) / n, 4),
        }

    payload = {
        "backbone": RERANKER_MODEL_ID,
        "method_citation": "Burges et al. (2005), Learning to Rank using Gradient Descent (RankNet pairwise preference objective) vs. pointwise BCE.",
        "dataset_summary": leak_info,
        "ablation_trials_on_val": ablation_trials,
        "validation_selected": {
            "preferred_config": preferred_config,
            "chosen_epochs": chosen_epochs,
            "val_mrr_at_5": best_trial["val_mrr_at_5"],
        },
        "retrain_logs_on_all_pairs": retrain_logs,
        "frozen_model_paths": {k: str(v) for k, v in frozen_dirs.items()},
        "public_eval_averages": averages,
        "public_eval_per_query": eval_rows,
        "rank_delta_forensics": rank_deltas,
    }
    out_path = ARTIFACTS_DIR / "task3_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved", out_path)
    print("Validation winner:", payload["validation_selected"])
    print("Public Eval Averages:", json.dumps(averages, indent=2))


if __name__ == "__main__":
    main()
