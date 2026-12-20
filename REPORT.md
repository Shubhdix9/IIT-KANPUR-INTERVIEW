# Vaidh: Forensic Legal AI Assistant — Technical Report

## 1. System Architecture & Design Principles
**Vaidh** is a local, CPU-only legal review application designed around **courtroom-defensible provenance** and **zero cross-client leakage**. Every extracted claim, search sentence, graph edge, and meeting minute links deterministically to its exact `(document_id, version_id, offset_start, offset_end)` or PDF page bounding box.
- **Client & Version Isolation (`src/core/isolation.py`, `src/ingestion/version_store.py`):** `IsolationGuard` enforces `public` vs. `matter-a` vs. `matter-b` boundaries across PDFs, `client_a_meeting.txt`, generated minutes, and `NamespaceCache` (keyed by `(matter_id, active_version_map_hash, query, filters)`). `VersionStore` tracks SHA-256 content hashes for exact-byte duplicate detection and immutable `v1 → v2` chains so old `v1` citations remain verifiable with an explicit superseding notice.
- **Critical-Token Shield & Visual Proof (`src/ingestion/pdf_processor.py`):** Combines PyMuPDF native text with EasyOCR (`en` / `hi`) + deterministic Legal Devanagari post-processing, flagging legal meaning-flippers (`not`, `नहीं`, currency amounts, dates, section numbers) and rendering yellow bounding-box overlays on the original PDF page.

## 2. Empirical Results Across Tasks 1–5

### Task 1 — OCR, NER & Corpus Coverage
- **OCR CER (`data/references/ocr_ground_truth.jsonl`):**
  - `controlled-ocr-en` (319 raw / 318 norm chars): **Raw CER = 0.0125**, **Normalized CER = 0.0094**; preserves `"not"`, `"OCR-2026-004"`, `"INR 480,000"`, `"INR 80,000"`.
  - `controlled-ocr-hi` (308 raw / 307 norm chars): Reading-order sorting yielded raw EasyOCR normalized CER = **0.0847**; deterministic Devanagari digit (`०-९`→`0-9`) & danda (`|`→`।`) post-processing reduced normalized CER to **0.0000** while preserving `"नहीं"`.
- **NER Sample (`n=23` across `petition.pdf`, `response_v1.pdf`, Contract Act p.31) & Duplicate Check:** **Precision = 0.9130, Recall = 0.9130, F1 = 0.9130** (`tp=21, fp=2, fn=2`; misses unsuffixed party names like `"Aster Components"`). Hindi duplicate PDFs matched identically by SHA-256 (`99f550c8...`).
- **Corpus Coverage:** **244 / 244** records, **1,000,000** source words, **4,606** paragraph-aligned chunks with verified zero-based Unicode offsets.

### Task 2 — Retrieval (`Q01–Q10`) & Mini GraphRAG
- **Matching Rule:** Same `document_id` + `text_sha256` + overlap $\ge \max(50, 20\%\text{ ref span})$, deduplicated by `chunk_id` before top-5. Dynamic `Q10` extracted from `petition.pdf` without hardcoding.
- **Results (`Q01–Q10`):** Using `BAAI/bge-small-en-v1.5` query prefix + contextual chunk metadata headers and sparse-tilted weighted RRF (`w_sparse=0.65, w_dense=0.35`): Sparse (`P-R@5=0.70, P-MRR@5=0.4250`), Dense (`0.40, 0.2000`, `Doc MRR@5=0.8750`), Hybrid (`P-R@5=0.50, P-MRR@5=0.2750, Top-20 P-R=0.80, Doc R@5=1.00`). Null `court`/`decision_date_to` filters preserve `Q09`'s `statute-contract-extract`, while `decision_date_to="2005-12-31"` on `Q06` excludes post-2005 decisions.
- **GraphRAG (12 public records, 27 nodes, 36 edges):** 2-hop provenance trails (`Query -> Indian Contract Act, 1872 :: Section 74 -> statute-contract-extract`) with verbatim supporting text and `"Mention does not imply judicial endorsement"` caution badges. Across `Q01, Q04, Q09`, Graph OFF vs. ON stayed at `P-R@5=0.6667, P-MRR@5=0.3333` because Hybrid already ranked target documents in top-5.

### Task 3 — Cross-Encoder Reranker & Controlled Ablation
- **Dataset (`artifacts/task3_dataset.jsonl`):** **134 checked rows** across **15 questions** (`T01–T15`) and **15 `train` case families** (11 train = 98 rows; 4 held-out val = 36 rows), including intra-document procedural hard negatives and BM25/Dense cross-document hard negatives, verified via `assert_zero_leakage()`.
- **Ablation (`cross-encoder/ms-marco-MiniLM-L-6-v2`, `lr=1.5e-5` with 10% warmup):** Pointwise BCE (`BCEWithLogitsLoss`) vs. Pairwise Margin (`MarginRankingLoss`, Burges et al., 2005). Both scored `val_MRR@5 = 1.00`; **`pairwise_margin` (`epochs=2`)** was selected on validation, then both were retrained on all 134 rows and frozen before public evaluation on the fixed Hybrid top-20 pool:
  - **Hybrid Baseline:** `P-R@5 = 0.5000`, `P-MRR@5 = 0.2750`, `Doc MRR@5 = 0.7833`
  - **Hybrid + Pointwise BCE:** `P-R@5 = 0.3000`, `P-MRR@5 = 0.2333`, **`Doc MRR@5 = 0.9333`**
  - **Hybrid + Pairwise Margin (Val-Selected):** `P-R@5 = 0.3000`, `P-MRR@5 = 0.2333`, **`Doc MRR@5 = 0.9333`**
  - *Honest Error Analysis:* Both rerankers boosted **Document MRR@5** from `0.7833` to **`0.9333`** (+0.1500), but because training `label=1` examples were `HEADNOTE`/`HELD` chunks near the top of judgments, the reranker favored headnote summaries over deep body paragraphs in `Q01`–`Q10`.

### Task 4 — Account Comparison, Claim Checking & Meeting Intelligence
- **Account Comparison & Claim Checker (`C01–C09` + 10 Unseen Generalization Tests):** Dynamic extraction (`petition.pdf` `INR 80,000`, `date="missing"`; `response_v1` `28 March 2026` → `response_v2` `30 March 2026`) generalized across unseen `Rs.`, `₹`, `DD/MM/YYYY`, and `Month DD, YYYY` formats. Slot-level Claim Checker achieved **Accuracy = 1.0000 (9/9)**, **False Acceptance Rate = 0.0000 (0/6)**, including counterfactual `C03` (`supported`) vs. `C04` (`unsupported`, date mismatch) and cross-client block `C07`.
- **12-Role Meeting Classifier (`distilroberta-base`):** Enriched with `[POS:{early|mid|late}] [SPK:{speaker}]` + surrounding turns, evaluated on identical `public_eval` spans (337 spans, 10 meetings; `client_a_meeting.txt` kept out of `train`/`dev`). **Macro-F1 jumped from `0.0245` (initial) → `0.8513` (fine-tuned)**. Chronological state tracking in Client A's minutes flagged rejected proposal `S036` (`superseded_by=S040`) and preserved `"not stated"` for unassigned/undated actions.

### Task 5 — Dependability, Optimization & Scaling
- **Single-Variable Benchmark (`Q01–Q10` on 244 records / 1M words, Intel i9-9980HK, 32 GiB RAM):** PyTorch Dynamic INT8 Quantization (`nn.Linear`, `bs=4`, `max_length=320`, `fp32` dense, uncached) reduced 5-run mean latency from **`7638.61 ms` → `7088.48 ms` (-7.2%)** with **exact quality preservation** (`P-MRR@5 = 0.2333, Doc MRR@5 = 0.9333`, peak RAM `1111.93 -> 1220.98 MiB`); adding `NamespaceCache` cut warm repeats to **`0.15 ms`**. **Decision: KEEP.**
- **Scaling:** At 10x–100x corpus size (46k–460k chunks), $O(N_{\text{chunks}})$ dense dot-product and BM25 scoring become the first bottlenecks; a GPU accelerates embedding and Cross-Encoder inference, while an ANN index (FAISS) is needed at scale. All 5 `scenario_checks.json` tests and all `pytest` invariants + generalization tests pass.
