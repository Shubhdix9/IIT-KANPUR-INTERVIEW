# AGENTS.md — Project Vaidh (IIT Kanpur Exploration Lab Applied AI Assignment)

## Mission
Build **Vaidh**, a local, CPU-only, courtroom-defensible legal AI assistant in Python + Streamlit for the IIT Kanpur CSE Exploration Lab assignment. Every extracted value, search answer, graph edge, claim verdict, and meeting note MUST link back to its exact verifiable source span. Never hallucinate; explicitly state when supplied text is insufficient.

## Hard Constraints (NEVER Violate)
1. **Local & Free Only:** Must run 100% locally on CPU. ZERO paid APIs, ZERO cloud LLMs, ZERO external keys, ZERO login screens.
2. **Exact Input Compliance:** Always read `data/required_inputs.json` first. Process ONLY:
   - `data/raw_pdfs/statute-contract_source_en.pdf` — **PDF page 31 ONLY** (1-indexed viewer page, NOT pages 1–31)
   - `data/raw_pdfs/statute-contract_source_hi.pdf` — **PDF page 2 ONLY**
   - `data/raw_pdfs/controlled_ocr_en_scan.pdf` — **PDF page 1 ONLY**
   - `data/raw_pdfs/controlled_ocr_hi_scan.pdf` — **PDF page 1 ONLY**
   - All 5 one-page client PDFs + duplicate check listed in `data/required_inputs.json`.
3. **Corpus Integrity:** Chunk all 244 records (~1M words) in `data/clean_corpus/documents.jsonl` WITHOUT recleaning the text. Preserve exact `document_id`, `char_start`, and `char_end`.
4. **Zero Data Leakage (Enforce via Automated Assert Tests):**
   - Task 3 Reranker training/validation MUST NEVER include any Task 2 public evaluation queries (`Q01`–`Q10`), reference passages, or public evaluation cases (including quoted excerpts inside other cases).
   - Task 3 validation MUST hold out **entire case families** (`splits.jsonl`), never random rows. Select hyperparameters ONLY on validation MRR@5, NEVER on public test scores.
   - Task 4 Meeting classifier MUST train ONLY on `data/meetings/train.jsonl` (80), tune ONLY on `dev.jsonl` (10), and evaluate on `public_eval.jsonl` (10). `client_a_meeting.txt` is in `public_eval` and MUST NEVER enter training.
5. **Zero Hardcoding:** Dynamically extract payment status, amounts, and dates from Client A PDFs. NEVER read `data/references/review_example.json` or `claim_checks.jsonl` `reference_status` to populate app answers—use them ONLY in offline scoring scripts.
6. **Strict Missing-Value Discipline:**
   - Petition payment date MUST render as `"missing"` (never borrow invoice date, due date, or reply date).
   - Meeting minutes MUST preserve `"not stated"` for missing owners/deadlines and MUST NOT convert tentative recommendations/questions or cancelled items into active actions.
7. **Strict Client Isolation:** Public library is shared. `matter-a` and `matter-b` files, transcripts, minutes, indexes, and caches MUST be namespace-isolated. Client B MUST NEVER surface Client A text, `A-CEDAR-741`, or `client_a_meeting.txt`.
8. **Immutable Version Pinning:** When Client A switches active reply to `response_v2.pdf` (30 March 2026), new comparisons update to v2, while old citations from `response_v1.pdf` MUST still open v1 (28 March 2026) and display a clear warning banner that a newer copy exists.
9. **Only 2 Trained Models:** Train ONLY (a) Task 3 Passage Reranker and (b) Task 4 12-Role Legal Meeting Classifier. All other components must use lightweight open-source models, libraries, or deterministic rules.
10. **Honest Measurement:** Never fake or cherry-pick metrics. Save raw logs, predictions, model checkpoints, and per-query scores under `artifacts/`. Unchanged or negative results are acceptable when accurately measured and explained.

## Tech Stack & Architecture
- **UI:** Clean, modern, light-themed Streamlit app (`app.py`) with high readability, crisp typography, structured forensic cards, and zero clutter/cyberpunk styling.
- **Core Modules (`src/`):**
  - `src/ingestion.py` (PyMuPDF + OCR fallback + Critical-Token Shield + SHA-256 versioning + NER + PDF bounding-box renderer)
  - `src/retrieval.py` (BM25 + local Sentence-Transformers Dense + Hybrid RRF + filter engine + Devil's Advocate Cited Answerer + Hard Citation Gate)
  - `src/graph_rag.py` (NetworkX 10–15 doc legal KG + verbatim edge provenance + Evidence Trail extractor)
  - `src/reranker.py` (Hard-negative miner + CPU reranker training/ablation + top-20 reranking + rank-delta tracker)
  - `src/evidence_review.py` (Dynamic payment extractor + slot-level contradiction claim checker + counterfactual runner)
  - `src/meetings.py` (Compact context-aware 12-role transformer fine-tuner + initial vs fine-tuned evaluator + Chronological Meeting State Tracker)
  - `src/security_perf.py` (Namespace-locked cache, client isolation guard, latency/RAM benchmarker, structured failure diagnostics)
- **Scripts (`scripts/`):** Reproducible CLI scripts for indexing, training, ablation, and evaluation.
- **Tests (`tests/`):** `pytest` suite covering every invariant (zero leakage, isolation, version pinning, critical tokens, counterfactuals).

## Coding & Verification Protocol
- Before writing code for any milestone, inspect actual JSON/JSONL schemas inside `data/` so zero field names are guessed.
- After every milestone, run `pytest` and the milestone's verification script. Fix all failures before reporting done.
- Keep functions clean, small, and clearly named—every key function and artifact path will be cited in the final report and viva interview.