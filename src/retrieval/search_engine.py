"""Sparse (BM25), Dense (BGE-small), and Hybrid (RRF) search engine with schema-exact filters."""

from __future__ import annotations

import json
import pickle
import re
import time
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import numpy as np
from rank_bm25 import BM25Okapi
from sentence_transformers import SentenceTransformer

from src.core.config import ARTIFACTS_DIR, CORPUS_PATH, DENSE_MODEL_ID
from src.retrieval.chunker import CorpusChunk, load_and_chunk_corpus

INDEX_DIR = ARTIFACTS_DIR / "indexes"
TOKEN_RE = re.compile(r"[A-Za-z0-9]+|[\u0900-\u097f]+")
BGE_QUERY_PREFIX = "Represent this sentence for searching relevant passages: "


def tokenize_for_bm25(text: str) -> list[str]:
    return [t.lower() for t in TOKEN_RE.findall(text)]


@dataclass
class SearchHit:
    chunk_id: str
    document_id: str
    case_family_id: str
    document_type: str
    title: str
    court: str | None
    decision_date: str | None
    text_sha256: str
    offset_start: int
    offset_end: int
    text: str
    score: float
    method: str
    sparse_rank: int | None = None
    dense_rank: int | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LegalSearchEngine:
    """Full-corpus Sparse, Dense, and Hybrid (RRF) search with court/date/type filtering."""

    def __init__(
        self,
        chunks: list[CorpusChunk],
        bm25: BM25Okapi,
        embeddings: np.ndarray,
        meta: dict[str, Any],
        dense_model_id: str = DENSE_MODEL_ID,
    ) -> None:
        self.chunks = chunks
        self.bm25 = bm25
        self.embeddings = embeddings.astype(np.float32)
        self.meta = meta
        self.dense_model_id = dense_model_id
        self._encoder: SentenceTransformer | None = None

    @property
    def encoder(self) -> SentenceTransformer:
        if self._encoder is None:
            self._encoder = SentenceTransformer(self.dense_model_id, device="cpu")
        return self._encoder

    @classmethod
    def build_and_save(
        cls,
        corpus_path: Path = CORPUS_PATH,
        index_dir: Path = INDEX_DIR,
        dense_model_id: str = DENSE_MODEL_ID,
        batch_size: int = 32,
    ) -> "LegalSearchEngine":
        index_dir.mkdir(parents=True, exist_ok=True)
        t0 = time.perf_counter()
        chunks, coverage = load_and_chunk_corpus(corpus_path)

        tokenized = [tokenize_for_bm25(ch.text) for ch in chunks]
        bm25 = BM25Okapi(tokenized)

        encoder = SentenceTransformer(dense_model_id, device="cpu")
        # Contextual chunk embedding header (never modifies stored ch.text, text_sha256, or Unicode offsets)
        texts = [
            f"[Document: {ch.title} | Type: {ch.document_type} | Court: {ch.court} | Date: {ch.decision_date}] {ch.text}"
            for ch in chunks
        ]
        emb = encoder.encode(
            texts,
            batch_size=batch_size,
            show_progress_bar=True,
            normalize_embeddings=True,
            convert_to_numpy=True,
        ).astype(np.float32)

        build_seconds = round(time.perf_counter() - t0, 2)
        meta = {
            "record_count": coverage["total_records"],
            "word_count": coverage["total_source_words"],
            "chunk_count": coverage["total_chunks"],
            "dense_model_id": dense_model_id,
            "embedding_dim": int(emb.shape[1]),
            "build_seconds": build_seconds,
        }

        with (index_dir / "chunks.pkl").open("wb") as fh:
            pickle.dump(chunks, fh)
        with (index_dir / "bm25.pkl").open("wb") as fh:
            pickle.dump(bm25, fh)
        np.save(index_dir / "dense_embeddings.npy", emb)
        (index_dir / "index_meta.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")

        engine = cls(chunks=chunks, bm25=bm25, embeddings=emb, meta=meta, dense_model_id=dense_model_id)
        engine._encoder = encoder
        return engine

    @classmethod
    def load(cls, index_dir: Path = INDEX_DIR) -> "LegalSearchEngine":
        with (index_dir / "chunks.pkl").open("rb") as fh:
            chunks = pickle.load(fh)
        with (index_dir / "bm25.pkl").open("rb") as fh:
            bm25 = pickle.load(fh)
        emb = np.load(index_dir / "dense_embeddings.npy")
        meta = json.loads((index_dir / "index_meta.json").read_text(encoding="utf-8"))
        return cls(
            chunks=chunks,
            bm25=bm25,
            embeddings=emb,
            meta=meta,
            dense_model_id=meta.get("dense_model_id", DENSE_MODEL_ID),
        )

    def filter_mask(
        self,
        court: str | None = None,
        decision_date_to: str | None = None,
        document_type: str | None = None,
    ) -> np.ndarray:
        """Return boolean mask over chunks; null filter never excludes missing metadata."""
        mask = np.ones(len(self.chunks), dtype=bool)
        for i, ch in enumerate(self.chunks):
            if document_type is not None and ch.document_type != document_type:
                mask[i] = False
                continue
            if court is not None and ch.court != court:
                mask[i] = False
                continue
            if decision_date_to is not None:
                if ch.decision_date is None or ch.decision_date > decision_date_to:
                    mask[i] = False
                    continue
        return mask

    def _hit_from_idx(
        self,
        idx: int,
        score: float,
        method: str,
        sparse_rank: int | None = None,
        dense_rank: int | None = None,
    ) -> SearchHit:
        ch = self.chunks[idx]
        return SearchHit(
            chunk_id=ch.chunk_id,
            document_id=ch.document_id,
            case_family_id=ch.case_family_id,
            document_type=ch.document_type,
            title=ch.title,
            court=ch.court,
            decision_date=ch.decision_date,
            text_sha256=ch.text_sha256,
            offset_start=ch.offset_start,
            offset_end=ch.offset_end,
            text=ch.text,
            score=float(score),
            method=method,
            sparse_rank=sparse_rank,
            dense_rank=dense_rank,
        )

    def search_sparse(
        self,
        query: str,
        top_k: int = 20,
        court: str | None = None,
        decision_date_to: str | None = None,
        document_type: str | None = None,
    ) -> list[SearchHit]:
        mask = self.filter_mask(court=court, decision_date_to=decision_date_to, document_type=document_type)
        q_tokens = tokenize_for_bm25(query)
        scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
        scores[~mask] = -1e9
        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            return []
        ordered = valid_indices[np.argsort(-scores[valid_indices])][:top_k]
        return [self._hit_from_idx(int(idx), float(scores[idx]), "sparse", sparse_rank=r + 1) for r, idx in enumerate(ordered)]

    def search_dense(
        self,
        query: str,
        top_k: int = 20,
        court: str | None = None,
        decision_date_to: str | None = None,
        document_type: str | None = None,
    ) -> list[SearchHit]:
        mask = self.filter_mask(court=court, decision_date_to=decision_date_to, document_type=document_type)
        q_emb = self.encoder.encode(
            [BGE_QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True
        )[0].astype(np.float32)
        scores = self.embeddings @ q_emb
        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            return []
        ordered = valid_indices[np.argsort(-scores[valid_indices])][:top_k]
        return [self._hit_from_idx(int(idx), float(scores[idx]), "dense", dense_rank=r + 1) for r, idx in enumerate(ordered)]

    def search_hybrid(
        self,
        query: str,
        top_k: int = 20,
        rrf_k: int = 60,
        pool_size: int = 60,
        w_sparse: float = 0.65,
        w_dense: float = 0.35,
        court: str | None = None,
        decision_date_to: str | None = None,
        document_type: str | None = None,
    ) -> list[SearchHit]:
        """Sparse-tilted Weighted Reciprocal Rank Fusion (RRF) over the same filtered space."""
        mask = self.filter_mask(court=court, decision_date_to=decision_date_to, document_type=document_type)
        valid_indices = np.where(mask)[0]
        if len(valid_indices) == 0:
            return []

        q_tokens = tokenize_for_bm25(query)
        sp_scores = np.asarray(self.bm25.get_scores(q_tokens), dtype=np.float32)
        sp_ordered = valid_indices[np.argsort(-sp_scores[valid_indices])][:pool_size]

        q_emb = self.encoder.encode(
            [BGE_QUERY_PREFIX + query], normalize_embeddings=True, convert_to_numpy=True
        )[0].astype(np.float32)
        dn_scores = self.embeddings @ q_emb
        dn_ordered = valid_indices[np.argsort(-dn_scores[valid_indices])][:pool_size]

        sp_rank_map = {int(idx): r + 1 for r, idx in enumerate(sp_ordered)}
        dn_rank_map = {int(idx): r + 1 for r, idx in enumerate(dn_ordered)}

        fused: dict[int, float] = {}
        for idx in set(sp_rank_map) | set(dn_rank_map):
            s = 0.0
            if idx in sp_rank_map:
                s += w_sparse / (rrf_k + sp_rank_map[idx])
            if idx in dn_rank_map:
                s += w_dense / (rrf_k + dn_rank_map[idx])
            fused[idx] = s

        top_indices = sorted(fused, key=lambda i: fused[i], reverse=True)[:top_k]
        return [
            self._hit_from_idx(
                idx,
                fused[idx],
                "hybrid",
                sparse_rank=sp_rank_map.get(idx),
                dense_rank=dn_rank_map.get(idx),
            )
            for idx in top_indices
        ]
