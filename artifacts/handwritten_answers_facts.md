# Verified Facts for Page-12 Handwritten Answers (2–4 Lines Each)

1. **PDF & Page Processed, Phrase, Fix:**
   - File/Function: `src/ingestion/pdf_processor.py::process_pdf_page()` & `extract_critical_tokens()`
   - Artifact: `data/raw_pdfs/controlled_ocr_en_scan.pdf` (page 1, `artifacts/task1_metrics.json`)
   - Quote: `"This is a controlled assessment page, not a court record. ... The amount received was INR 80,000."`
   - Measured CER: EN raw CER = `0.0125`, normalized CER = `0.0094` (HI raw CER = `0.0032`, normalized = `0.0`). Critical-Token Shield preserves `"not"` and `"INR 80,000"`.

2. **Duplicate Check & Old Citation Reference:**
   - File/Function: `src/ingestion/version_store.py::VersionStore.register_document()` & `resolve_citation()`
   - Artifact: `artifacts/task1_metrics.json` (`duplicate_check`) & `artifacts/task5_scenario_checks.json`
   - Duplicate: `statute_contract_source_hi.pdf` and `statute_contract_source_hi_duplicate.pdf` share identical SHA-256 bytes (`status="duplicate_exact_bytes"`).
   - Old citation: `VersionStore.resolve_citation("matter-a-response", "v1")` still opens `response_v1.pdf` (28 March 2026) with `is_superseded=True, newer_version_id="v2"`.

3. **Query ID Top-1 Doc IDs & Corpus Coverage:**
   - File/Function: `src/retrieval/search_engine.py::LegalSearchEngine.search_sparse/dense/hybrid()`
   - Artifact: `artifacts/indexes/index_meta.json` & `artifacts/task2_metrics.json`
   - Coverage: `244` records / `1,000,000` words (`4606` chunks).
   - Query `Q01` top-1 docs: Sparse=`sc-26aa2adfaf277f30`, Dense=`sc-26aa2adfaf277f30`, Hybrid=`sc-26aa2adfaf277f30`.

4. **Graph Path & 3-Query Graph OFF vs. ON:**
   - File/Function: `src/retrieval/graph_rag.py::LegalKnowledgeGraph.expand_hits()`
   - Artifact: `artifacts/task2_graph_metrics.json`
   - Path (`Q09`): `Query -> Indian Contract Act, 1872 :: Section 74 -> statute-contract-extract` (`statute-contract-extract §11960-12199`).
   - 3-Query Averages (`Q01, Q04, Q09`): OFF Passage Recall@5=`0.6667`, MRR@5=`0.3333` | ON Passage Recall@5=`0.6667`, MRR@5=`0.3333` (unchanged because Hybrid already retrieved the target docs in top-5).

5. **Hard-Negative Row & Zero-Leakage Check:**
   - File/Function: `scripts/mine_reranker_pairs.py` & `src/reranker/dataset_builder.py::assert_zero_leakage()`
   - Artifact: `artifacts/task3_dataset.jsonl` row `R003` (`question_id=T01`, `split=train`, `document_id=sc-2844eb1ef658b157`, `label=0`).
   - Reason: BM25/Dense high-scoring hard negative sharing termination/service terms with LIC Rule 12A but deciding an unrelated textile dispute. `assert_zero_leakage()` enforces `split=="train"` and blocks any >=80-char public reference overlap.

6. **Two Ablation Runs & Rank Movement:**
   - File/Function: `scripts/train_reranker.py::train_reranker_config()`
   - Artifact: `artifacts/task3_metrics.json`
   - Ablation (one change: loss objective `BCEWithLogitsLoss` vs `MarginRankingLoss(margin=1.0)` on `cross-encoder/ms-marco-MiniLM-L-6-v2`):
     - `pointwise_bce`: Passage R@5=`0.3`, Passage MRR@5=`0.2333`, Doc MRR@5=`0.9333`
     - `pairwise_margin` (val-selected): Passage R@5=`0.3`, Passage MRR@5=`0.2333`, Doc MRR@5=`0.9333`
   - Rank movement (`Q06`): gold passage moved `Hybrid #9 -> Reranked #5 (+4)`.

7. **28 March Counterfactual (`C03` vs `C04`) & Missing Petition Date:**
   - File/Function: `src/review/claim_checker.py::check_claim()` & `src/review/account_compare.py::extract_payment_account()`
   - Artifact: `artifacts/task4_claims_metrics.json`
   - `C03` (`response_v1.pdf`, 28 March 2026) -> `supported`; `C04` (`response_v2.pdf`, 30 March 2026) -> `unsupported` (`Date mismatch`).
   - Petition `payment_date` is stored strictly as `"missing"`.

8. **Meeting Classifier Fine-Tuning, Context Example & Minutes State:**
   - File/Function: `scripts/train_meeting_model.py` & `src/review/minutes_engine.py::generate_client_a_minutes()`
   - Artifact: `artifacts/task4_meeting_metrics.json` & `artifacts/client_a_minutes.json`
   - `public_eval` Macro-F1: Initial `0.0245` -> Fine-Tuned `0.8513`.
   - Context example: `S017` (`client_a_meeting.txt`) disambiguated from `RISK` -> `ACTION_ITEM` using `prev_context`/`next_context` (`by 10 April 2026`).
   - State handling: `S036 -> S040` marked `rejected_or_deferred`; unassigned/undated actions (`S033`, `S043`) preserve `"not stated"`.

9. **Client A Correction vs. Client B Isolation:**
   - File/Function: `src/core/isolation.py::IsolationGuard.check_access()` & `NamespaceCache.get()`
   - Artifact: `artifacts/task5_scenario_checks.json`
   - Client A current `response_v2.pdf` date = `30 March 2026`, while `v1` citation still opens `28 March 2026`.
   - Switching to `matter-b` loads only `private_note.pdf` / `response.pdf` (no `A-CEDAR-741`, no Client A minutes, and `NamespaceCache` blocks cross-client keys).

10. **Tested Optimization & Before/After Measurement:**
    - File/Function: `scripts/profile_optimization.py`
    - Artifact: `artifacts/task5_benchmark.json`
    - Change: Single-variable PyTorch Dynamic INT8 Quantization (`torch.ao.quantization.quantize_dynamic` on `nn.Linear`, `bs=4`, `max_length=320`, `fp32` dense embeddings, uncached) across 5 repeats on `Q01–Q10`.
    - Before (FP32 uncached): mean `7638.61 ms` (median `7568.22 ms`, peak `1111.93 MiB`).
    - After (INT8 uncached): mean `7088.48 ms` (median `7085.47 ms`, peak `1220.98 MiB`), quality preserved (`Passage MRR@5=0.2333`, `Doc MRR@5=0.9333`). Row 3 (INT8 + `NamespaceCache`): run 1 `7011.1 ms`, warm median `0.15 ms`. Decision: `KEEP` (`7.2%` uncached latency reduction with zero quality loss).
