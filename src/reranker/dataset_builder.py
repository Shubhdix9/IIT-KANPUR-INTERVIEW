"""Zero-leakage validation and dataset loading for Task 3 reranker."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from src.core.config import ARTIFACTS_DIR, EVAL_QUERIES_PATH, EVAL_REFS_PATH, SPLITS_PATH

TASK3_DATASET_PATH = ARTIFACTS_DIR / "task3_dataset.jsonl"


def assert_zero_leakage(
    rows: list[dict[str, Any]],
    splits_path: Path = SPLITS_PATH,
    eval_queries_path: Path = EVAL_QUERIES_PATH,
    eval_refs_path: Path = EVAL_REFS_PATH,
) -> dict[str, Any]:
    """Hard-fail if any Task 3 row leaks non-train splits, public queries, or reference passages."""
    splits_map = {
        s["document_id"]: s
        for s in (json.loads(line) for line in splits_path.open("r", encoding="utf-8"))
    }
    eval_queries = [json.loads(line) for line in eval_queries_path.open("r", encoding="utf-8")]
    eval_q_texts = {q["question"].strip().lower() for q in eval_queries}

    eval_refs = [json.loads(line) for line in eval_refs_path.open("r", encoding="utf-8")]
    ref_doc_ids: set[str] = set()
    ref_snippets: list[str] = []
    for r in eval_refs:
        for p in r["relevant_passages"]:
            ref_doc_ids.add(p["document_id"])
            txt = p.get("exact_text", "")
            if len(txt) >= 80:
                # Sample 80-char windows across the reference passage to catch quoted text inside other cases
                for start in range(0, len(txt) - 79, 40):
                    ref_snippets.append(txt[start : start + 80].lower())

    ref_families = {splits_map[d]["case_family_id"] for d in ref_doc_ids if d in splits_map}
    non_train_families = {
        s["case_family_id"] for s in splits_map.values() if s["split"] != "train"
    }
    forbidden_families = ref_families | non_train_families

    seen_keys: set[tuple[str, str, int, int]] = set()
    for idx, row in enumerate(rows):
        did = row["document_id"]
        sp = splits_map.get(did)
        assert sp is not None, f"Row {idx}: document_id '{did}' missing from splits.jsonl"
        assert sp["split"] == "train", (
            f"Row {idx}: document_id '{did}' has split='{sp['split']}' (must be 'train')"
        )
        fam = sp["case_family_id"]
        assert fam not in forbidden_families, (
            f"Row {idx}: case_family_id '{fam}' overlaps with public eval or non-train split"
        )
        assert row["case_family_id"] == fam, (
            f"Row {idx}: case_family_id mismatch ({row['case_family_id']} != {fam})"
        )

        q_low = row["question"].strip().lower()
        assert q_low not in eval_q_texts, f"Row {idx}: question matches public eval query"

        p_low = row["passage"].lower()
        for snip in ref_snippets:
            assert snip not in p_low, (
                f"Row {idx}: passage in {did} contains >=80-char substring from public reference passage"
            )

        dedup_key = (row["question_id"], did, int(row["offset_start"]), int(row["offset_end"]))
        assert dedup_key not in seen_keys, f"Row {idx}: duplicate (question_id, doc, offsets) {dedup_key}"
        seen_keys.add(dedup_key)

    train_fams = {r.get("question_case_family_id", r["case_family_id"]) for r in rows if r["split"] == "train"}
    val_fams = {r.get("question_case_family_id", r["case_family_id"]) for r in rows if r["split"] == "val"}
    assert not (train_fams & val_fams), f"Case family overlap between train and val: {train_fams & val_fams}"

    return {
        "checked_rows": len(rows),
        "distinct_questions": len({r["question_id"] for r in rows}),
        "train_families": len(train_fams),
        "val_families": len(val_fams),
        "leakage_checks_passed": True,
    }


def load_task3_dataset(path: Path = TASK3_DATASET_PATH) -> list[dict[str, Any]]:
    return [json.loads(line) for line in path.open("r", encoding="utf-8")]
