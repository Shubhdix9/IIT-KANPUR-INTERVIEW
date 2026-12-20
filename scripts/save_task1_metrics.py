"""Persist verified Task 1 OCR CER (raw + post-processed), >=20 NER eval, duplicate check, and coverage."""

from __future__ import annotations

import json

from src.core.config import (
    ARTIFACTS_DIR,
    CORPUS_PATH,
    MATTER_A_DIR,
    OCR_GT_PATH,
    RAW_PDFS_DIR,
    load_required_inputs,
)
from src.ingestion.ner_extractor import evaluate_entities, extract_entities
from src.ingestion.pdf_processor import compute_cer, process_pdf_page
from src.ingestion.version_store import VersionStore
from src.retrieval.chunker import load_and_chunk_corpus


def main() -> None:
    ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)

    # 1. OCR CER (both raw EasyOCR and deterministic post-processed)
    ocr_results = []
    for line in OCR_GT_PATH.open("r", encoding="utf-8"):
        row = json.loads(line)
        pdf_path = RAW_PDFS_DIR.parent.parent / row["path"]
        ext = process_pdf_page(pdf_path, row["page"], language=row["language"], force_ocr=True)
        raw_cer = compute_cer(ext.ocr_text or "", row["reference_text"])
        post_cer = compute_cer(ext.text, row["reference_text"])
        ocr_results.append(
            {
                "document_id": row["document_id"],
                "language": row["language"],
                "path": row["path"],
                "page": row["page"],
                "method_used": ext.method_used,
                "critical_tokens": ext.critical_tokens,
                "raw_easyocr_cer": raw_cer,
                "cer": post_cer,
            }
        )

    # 2. Expanded >=20-entity NER evaluation across petition.pdf, response_v1.pdf, and Contract Act p.31
    ner_cases = [
        (
            "data/matters/matter-a/petition.pdf",
            MATTER_A_DIR / "petition.pdf",
            1,
            [
                ("INVOICE_OR_REF", "PO-2026-17"),
                ("INVOICE_OR_REF", "INV-2026-017"),
                ("AMOUNT", "INR 480,000"),
                ("DATE", "12 February 2026"),
                ("DATE", "15 March 2026"),
                ("AMOUNT", "INR 80,000"),
                ("AMOUNT", "INR 400,000"),
                ("DATE", "29 March 2026"),
                ("INVOICE_OR_REF", "A-CEDAR-741"),
                ("ORG_OR_PARTY", "Aster Components"),  # honest failure mode: unsuffixed org name
            ],
        ),
        (
            "data/matters/matter-a/response_v1.pdf",
            MATTER_A_DIR / "response_v1.pdf",
            1,
            [
                ("INVOICE_OR_REF", "PO-2026-17"),
                ("INVOICE_OR_REF", "INV-2026-017"),
                ("AMOUNT", "INR 480,000"),
                ("DATE", "28 March 2026"),
                ("INVOICE_OR_REF", "TXN-CEDAR-17"),
                ("DATE", "29 March 2026"),
                ("INVOICE_OR_REF", "A-CEDAR-741"),
            ],
        ),
        (
            "data/raw_pdfs/statute-contract_source_en.pdf (p.31)",
            RAW_PDFS_DIR / "statute-contract_source_en.pdf",
            31,
            [
                ("ORG_OR_PARTY", "Central Government"),
                ("ORG_OR_PARTY", "State Government"),
                ("AMOUNT", "Rs. 1,000"),
                ("AMOUNT", "Rs. 500"),
                ("AMOUNT", "Rs. 5,000"),
                ("LAW_REF", "Act 6 of 1899"),
            ],
        ),
    ]

    total_tp = total_fp = total_fn = 0
    per_doc_ner = []
    for label_path, fpath, page_num, gold in ner_cases:
        txt = process_pdf_page(fpath, page_num, language="en").text
        preds = extract_entities(txt)
        ev = evaluate_entities(preds, gold)
        total_tp += ev["tp"]
        total_fp += ev["fp"]
        total_fn += ev["fn"]
        per_doc_ner.append({"document": label_path, "sample_size": len(gold), **ev})

    prec = total_tp / (total_tp + total_fp) if (total_tp + total_fp) > 0 else 0.0
    rec = total_tp / (total_tp + total_fn) if (total_tp + total_fn) > 0 else 0.0
    f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0

    # 3. Duplicate check
    req = load_required_inputs()
    store = VersionStore()
    orig_path = RAW_PDFS_DIR.parent.parent / req["duplicate_check"]["original"]
    alias_path = RAW_PDFS_DIR.parent.parent / req["duplicate_check"]["alias"]
    _, info_orig = store.register_document("statute-hi", "v1", "public", orig_path)
    _, info_dup = store.register_document("statute-hi-dup", "v1", "public", alias_path)

    # 4. Corpus chunker coverage
    _, chunker_stats = load_and_chunk_corpus(CORPUS_PATH)

    payload = {
        "ocr_evaluation": ocr_results,
        "ner_sample_evaluation": {
            "sample_size": sum(len(g) for _, _, _, g in ner_cases),
            "metrics": {
                "tp": total_tp,
                "fp": total_fp,
                "fn": total_fn,
                "precision": round(prec, 4),
                "recall": round(rec, 4),
                "f1": round(f1, 4),
            },
            "per_document": per_doc_ner,
        },
        "duplicate_check": {"original": info_orig, "duplicate": info_dup},
        "corpus_coverage": chunker_stats,
        "limitations": [
            "Raw EasyOCR Hindi outputs Devanagari numerals (e.g. ४,८०,०००) and '|' instead of '।'; deterministic legal Devanagari post-processing reduces Hindi normalized CER significantly while preserving 'नहीं'.",
            "Rule-based NER misses unsuffixed party names such as 'Aster Components' (logged as FN in the 23-entity eval) and flags 'Horizon Assemblies' only if suffixed.",
        ],
    }
    out_path = ARTIFACTS_DIR / "task1_metrics.json"
    out_path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")
    print("Saved", out_path)
    for r in ocr_results:
        print(f"OCR {r['document_id']}: raw_norm_cer={r['raw_easyocr_cer']['normalized_cer']} -> post_norm_cer={r['cer']['normalized_cer']}")
    print("NER (n=23):", payload["ner_sample_evaluation"]["metrics"])


if __name__ == "__main__":
    main()
