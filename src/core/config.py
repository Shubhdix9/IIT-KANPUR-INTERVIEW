"""Central configuration and data path registry for Vaidh."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

PROJECT_ROOT: Path = Path(__file__).resolve().parents[2]
DATA_DIR: Path = PROJECT_ROOT / "data"
ARTIFACTS_DIR: Path = PROJECT_ROOT / "artifacts"

REQUIRED_INPUTS_PATH: Path = DATA_DIR / "required_inputs.json"
SCENARIO_CHECKS_PATH: Path = DATA_DIR / "scenario_checks.json"
DOCUMENT_MANIFEST_PATH: Path = DATA_DIR / "document_manifest.json"

CORPUS_PATH: Path = DATA_DIR / "clean_corpus" / "documents.jsonl"
SPLITS_PATH: Path = DATA_DIR / "clean_corpus" / "splits.jsonl"

EVAL_QUERIES_PATH: Path = DATA_DIR / "evaluation" / "retrieval_queries.jsonl"
EVAL_REFS_PATH: Path = DATA_DIR / "evaluation" / "retrieval_reference_passages.jsonl"

OCR_GT_PATH: Path = DATA_DIR / "references" / "ocr_ground_truth.jsonl"
CLAIM_CHECKS_PATH: Path = DATA_DIR / "references" / "claim_checks.jsonl"
REVIEW_EXAMPLE_PATH: Path = DATA_DIR / "references" / "review_example.json"

MEETINGS_DIR: Path = DATA_DIR / "meetings"
MEETING_LABELS_PATH: Path = MEETINGS_DIR / "label_schema.json"
MEETING_TRAIN_PATH: Path = MEETINGS_DIR / "train.jsonl"
MEETING_DEV_PATH: Path = MEETINGS_DIR / "dev.jsonl"
MEETING_EVAL_PATH: Path = MEETINGS_DIR / "public_eval.jsonl"
CLIENT_A_MEETING_PATH: Path = MEETINGS_DIR / "client_a_meeting.txt"

RAW_PDFS_DIR: Path = DATA_DIR / "raw_pdfs"
MATTER_A_DIR: Path = DATA_DIR / "matters" / "matter-a"
MATTER_B_DIR: Path = DATA_DIR / "matters" / "matter-b"

# Pretrained CPU-friendly model identifiers
DENSE_MODEL_ID: str = "BAAI/bge-small-en-v1.5"
RERANKER_MODEL_ID: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
MEETING_MODEL_ID: str = "distilroberta-base"


def load_required_inputs() -> dict[str, Any]:
    """Load data/required_inputs.json as a dictionary."""
    with REQUIRED_INPUTS_PATH.open("r", encoding="utf-8") as fh:
        return json.load(fh)
