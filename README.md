# Vaidh — Forensic Legal AI Assistant

A local, CPU-only legal document review, retrieval, GraphRAG, claim verification, and meeting-intelligence application built for the IIT Kanpur Exploration Lab Applied AI Developer Assignment.

## 1. Software & Hardware Requirements
- **Tested Hardware:** Apple MacBook Pro, Intel Core i9-9980HK @ 2.40GHz (8 cores / 16 threads), 32 GiB RAM, CPU-only (no GPU or paid APIs required).
- **OS & Python:** macOS / Linux, **Python 3.12** (Intel macOS `x86_64` requires Python <= 3.12 for `torch==2.2.2` + `numpy<2.0.0`, enforced via PEP 508 markers in `requirements.txt`).
- **Data Location:** Keep the supplied `data/` folder directly at the repository root (`Applied_AI_Student_Pack/data/`), matching `data/required_inputs.json`.

## 2. Fresh Installation
```bash
python3.12 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
```
*Note on initial model downloads & included artifacts:* First-time runs download `easyocr` EN/HI weights (~100 MB), `BAAI/bge-small-en-v1.5` (~133 MB), `cross-encoder/ms-marco-MiniLM-L-6-v2` (~91 MB), and `distilroberta-base` (~318 MB) from Hugging Face / EasyOCR. Pre-built full-corpus indexes (`artifacts/indexes/`, 19 MB) and frozen checkpoints (`artifacts/models/reranker_pairwise_margin/`, `artifacts/models/reranker_pointwise_bce/`, each 88 MB; `artifacts/models/meeting_classifier/`, 318 MB) are included so the UI and evaluators run offline out of the box.

## 3. Reproduce Indexes, Models & Evaluations
All scripts run from the repository root with `.venv` activated:
1. **Task 1 metrics (OCR CER, NER sample, duplicate check, corpus chunker):**
   ```bash
   python -m scripts.save_task1_metrics
   ```
2. **Task 2 indexes (244 records / 1,000,000 words / 4,606 chunks; ~5.8 min on CPU):**
   ```bash
   python -m scripts.build_indexes
   python -m scripts.eval_task2
   ```
3. **Task 3 Reranker (134 checked hard-negative pairs across 15 questions & 15 train families, validation ablation, freeze both configs, eval Q01–Q10; ~5 min on CPU):**
   ```bash
   python -m scripts.mine_reranker_pairs
   python -m scripts.train_reranker
   ```
   *Loading either saved reranker directly:* Instantiate `CrossEncoderReranker(ARTIFACTS_DIR / "models" / "reranker_pairwise_margin")` (validation-selected) or `CrossEncoderReranker(ARTIFACTS_DIR / "models" / "reranker_pointwise_bce")`, or toggle between both in **Tab 2 (Legal Research & GraphRAG)** of `app.py`.
4. **Task 4 Meeting Classifier (`distilroberta-base`) & Claim Checker (80 train / 10 dev / 10 public_eval; ~45 min on CPU for dev tuning trials):**
   ```bash
   python -m scripts.train_meeting_model
   python -m scripts.eval_task4
   ```
   *Loading saved meeting model directly:* `ContextualMeetingClassifier(ARTIFACTS_DIR / "models" / "meeting_classifier")`.
5. **Task 5 Benchmarks, Scenario Checks, Invariant Suite & Handwritten Reference:**
   ```bash
   python -m scripts.profile_optimization
   python -m tests.run_scenario_checks
   python -m scripts.generate_handwritten_reference
   python -m pytest -v
   ```

## 4. Launch the Application & Reset Demo
```bash
streamlit run app.py
```
Use the sidebar **Active Client Matter** (`Client A (matter-a)` / `Client B (matter-b)`), **Client A Active Reply Version** (`response_v1.pdf` / `response_v2.pdf`), and **Reset Demo State** button to reset session caches and version state at any time.

## 5. Testing with Unseen / Private Datasets (UI & CLI)
- **UI (Tab 6 — Live Unseen Data Evaluator):** Upload any unseen `.pdf`, `.jsonl`/`.csv` queries or claims, dual conflicting PDFs, or `.txt`/`.jsonl` meeting transcripts; outputs auto-score if gold labels are present and download as JSON without modifying `data/` or `artifacts/`.
- **CLI (`scripts/predict_unseen.py`):**
  - PDF OCR & NER: `python -m scripts.predict_unseen --pdf <file.pdf> --page 1`
  - Batch Queries (+ INT8): `python -m scripts.predict_unseen --queries <queries.jsonl> --use-int8`
  - Dual PDFs / Claims: `python -m scripts.predict_unseen --compare-pdfs <a.pdf> <b.pdf> --claims <claims.jsonl>`
  - Meeting Transcript: `python -m scripts.predict_unseen --meeting <transcript.txt>`

## 6. Assumptions, Reused Libraries & AI Assistance
- **OCR choice:** Used pure-Python `easyocr==1.7.2` (with optional `pytesseract` fallback if `tesseract` binary is present) to avoid source-compiling Homebrew C++ dependencies on Intel macOS.
- **Reused libraries:** `PyMuPDF (fitz)`, `easyocr`, `Pillow`, `rank-bm25`, `sentence-transformers`, `transformers`, `torch`, `numpy<2`, `pyarrow<26`, `networkx`, `scikit-learn`, `streamlit`, `psutil`, `pytest`.
- **AI assistance:** Used AI coding assistance for boilerplate scaffolding, test authoring, and documentation formatting; all datasets, metrics, leakage assertions, and model runs were executed and verified locally on the supplied data.
- **Known limitations:** Raw EasyOCR Hindi outputs Devanagari numerals (`४,८०,०००`) and `|` instead of `।` (8.47% raw normalized CER after reading-order sorting), which deterministic legal Devanagari post-processing reduces to 0.0% while preserving `नहीं`. Task 3's 134-pair dataset uses `HEADNOTE`/`HELD` chunks as positives, boosting Document MRR@5 (`0.7833 -> 0.9333`) while occasionally favoring headnotes over deep body paragraphs on `Q01`–`Q10`. Out-of-domain unseen meeting transcripts exhibit zero-shot domain shift (~0.57 Macro-F1 vs. `0.8513` on `public_eval`).
- **Test suites:** Run `python -m pytest -v` (runs [test_invariants.py](tests/test_invariants.py), [test_generalization.py](tests/test_generalization.py), and [test_unseen_sandbox.py](tests/test_unseen_sandbox.py)).
