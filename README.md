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
*Note on initial model downloads:* First-time runs download `easyocr` EN/HI weights (~100 MB), `BAAI/bge-small-en-v1.5` (~133 MB), `cross-encoder/ms-marco-MiniLM-L-6-v2` (~91 MB), and `distilbert-base-uncased` (~268 MB) from Hugging Face / EasyOCR. Once cached locally, the application runs fully offline.

## 3. Reproduce Indexes, Models & Evaluations
All scripts run from the repository root with `.venv` activated:
1. **Task 1 metrics (OCR CER, NER sample, duplicate check, corpus chunker):**
   ```bash
   python -m scripts.save_task1_metrics
   ```
2. **Task 2 indexes (244 records / 1,000,000 words / 4,606 chunks; ~5.5 min on CPU):**
   ```bash
   python -m scripts.build_indexes
   python -m scripts.eval_task2
   ```
3. **Task 3 Reranker (72 hard-negative pairs, validation ablation, freeze both configs, eval Q01–Q10; ~5 min on CPU):**
   ```bash
   python -m scripts.mine_reranker_pairs
   python -m scripts.train_reranker
   ```
4. **Task 4 Meeting Classifier & Claim Checker (80 train / 10 dev / 10 public_eval; ~45 min on CPU for 2 dev trials x 4 epochs):**
   ```bash
   python -m scripts.train_meeting_model
   python -m scripts.eval_task4
   ```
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

## 5. Assumptions, Reused Libraries & AI Assistance
- **OCR choice:** Used pure-Python `easyocr==1.7.2` (with optional `pytesseract` fallback if `tesseract` binary is present) to avoid source-compiling 25 Homebrew C++ dependencies on Intel macOS.
- **Reused libraries:** `PyMuPDF (fitz)`, `easyocr`, `rank-bm25`, `sentence-transformers`, `transformers`, `torch`, `networkx`, `scikit-learn`, `streamlit`, `psutil`, `pytest`.
- **AI assistance:** Used AI coding assistance for boilerplate scaffolding, test authoring, and documentation formatting; all datasets, metrics, leakage assertions, and model runs were executed and verified locally on the supplied data.
- **Known limitations:** Raw EasyOCR Hindi outputs Devanagari numerals (`४,८०,०००`) and `|` instead of `।` (8.47% raw normalized CER after reading-order sorting), which deterministic legal Devanagari post-processing reduces to 0.0% while preserving `नहीं`. Task 3's 134-pair dataset uses `HEADNOTE`/`HELD` chunks as positives, boosting Document MRR@5 (`0.7833 -> 0.9333`) while occasionally favoring headnotes over deep body paragraphs.
- **Test suites:** Run `python -m pytest -v tests/test_invariants.py tests/test_generalization.py` to verify all core invariants and unseen-format generalization tests.
