"""Cross-Encoder Reranker wrapper for Task 3 (Pointwise BCE & Pairwise Margin configs)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from src.core.config import RERANKER_MODEL_ID
from src.retrieval.search_engine import SearchHit


class CrossEncoderReranker:
    """Scores (question, passage) pairs using a fine-tuned Cross-Encoder."""

    def __init__(self, model_dir_or_id: str | Path = RERANKER_MODEL_ID, max_length: int = 256) -> None:
        self.model_path = str(model_dir_or_id)
        self.max_length = max_length
        self.tokenizer = AutoTokenizer.from_pretrained(self.model_path)
        self.model = AutoModelForSequenceClassification.from_pretrained(self.model_path, num_labels=1)
        self.model.to("cpu")
        self.model.eval()

    @torch.no_grad()
    def score_pairs(self, query: str, passages: list[str], batch_size: int = 16) -> list[float]:
        if not passages:
            return []
        scores: list[float] = []
        for i in range(0, len(passages), batch_size):
            batch_p = passages[i : i + batch_size]
            enc = self.tokenizer(
                [query] * len(batch_p),
                batch_p,
                padding=True,
                truncation=True,
                max_length=self.max_length,
                return_tensors="pt",
            )
            logits = self.model(**enc).logits.squeeze(-1)
            if logits.ndim == 0:
                scores.append(float(logits.item()))
            else:
                scores.extend(float(x) for x in logits.tolist())
        return scores

    def rerank_hits(self, query: str, pool: list[SearchHit], method_label: str = "reranked") -> list[dict[str, Any]]:
        """Score and sort a fixed candidate pool, returning hits + rank-delta metadata."""
        if not pool:
            return []
        scores = self.score_pairs(query, [h.text for h in pool])
        indexed = list(enumerate(zip(pool, scores), start=1))
        indexed.sort(key=lambda item: item[1][1], reverse=True)

        reranked: list[dict[str, Any]] = []
        for new_rank, (orig_rank, (hit, r_score)) in enumerate(indexed, start=1):
            updated_hit = SearchHit(**{**hit.to_dict(), "score": float(r_score), "method": method_label})
            reranked.append(
                {
                    "hit": updated_hit,
                    "original_rank": orig_rank,
                    "reranked_rank": new_rank,
                    "rank_delta": orig_rank - new_rank,
                    "rerank_score": round(float(r_score), 4),
                }
            )
        return reranked
