"""Task 5: Clean Single-Variable CPU Optimization Benchmark (Dynamic INT8 Quantization vs FP32)."""

from __future__ import annotations

import json
import platform
import statistics
import subprocess
import time
from typing import Any

import psutil
import torch

from src.core.config import ARTIFACTS_DIR, EVAL_QUERIES_PATH, EVAL_REFS_PATH, MATTER_A_DIR
from src.core.diagnostics import current_rss_mib
from src.core.isolation import NamespaceCache
from src.ingestion.pdf_processor import process_pdf_page
from src.reranker.rerank_model import CrossEncoderReranker
from src.retrieval.qa_grounding import derive_petition_question
from src.retrieval.search_engine import LegalSearchEngine
from scripts.eval_task2 import score_top5


def _hardware_info() -> dict[str, Any]:
    try:
        cpu = subprocess.check_output(["sysctl", "-n", "machdep.cpu.brand_string"], text=True).strip()
    except Exception:
        cpu = platform.processor() or "CPU"
    total_ram_gib = round(psutil.virtual_memory().total / (1024.0 ** 3), 1)
    return {
        "cpu": cpu,
        "logical_cores": psutil.cpu_count(logical=True),
        "ram_gib": total_ram_gib,
        "python": platform.python_version(),
        "torch": torch.__version__,
        "device": "cpu",
    }


def _run_10_queries(
    engine: LegalSearchEngine,
    reranker: CrossEncoderReranker,
    queries: list[dict[str, Any]],
    q10_text: str,
    refs_map: dict[str, list[dict[str, Any]]],
    batch_size: int = 4,
    cache: NamespaceCache | None = None,
    matter_id: str = "matter-a",
    version_hash: str = "v1",
) -> tuple[float, float, dict[str, float]]:
    t0 = time.perf_counter()
    peak_rss = current_rss_mib()
    p_recalls, p_mrrs, d_mrrs = [], [], []

    for q in queries:
        qid = q["query_id"]
        q_text = q10_text if q["input_type"] == "petition" else q["question"]
        filters = {
            "court": q.get("court"),
            "decision_date_to": q.get("decision_date_to"),
            "document_type": q.get("document_type"),
        }
        key = None
        if cache is not None:
            key = cache.make_key(matter_id, version_hash, q_text, filters)
            cached = cache.get(key, expected_matter=matter_id)
            if cached is not None:
                scores = cached
                p_recalls.append(scores["passage_recall_at_5"])
                p_mrrs.append(scores["passage_mrr_at_5"])
                d_mrrs.append(scores["doc_mrr_at_5"])
                continue

        pool = engine.search_hybrid(
            q_text,
            top_k=20,
            court=filters["court"],
            decision_date_to=filters["decision_date_to"],
            document_type=filters["document_type"],
        )
        r_scores = reranker.score_pairs(q_text, [h.text for h in pool], batch_size=batch_size)
        ordered = [h for h, _ in sorted(zip(pool, r_scores), key=lambda x: x[1], reverse=True)]
        scores = score_top5(ordered, refs_map[qid])

        if cache is not None and key is not None:
            cache.set(key, scores, expected_matter=matter_id)

        p_recalls.append(scores["passage_recall_at_5"])
        p_mrrs.append(scores["passage_mrr_at_5"])
        d_mrrs.append(scores["doc_mrr_at_5"])
        peak_rss = max(peak_rss, current_rss_mib())

    elapsed_ms = (time.perf_counter() - t0) * 1000.0
    quality = {
        "avg_passage_recall_at_5": round(sum(p_recalls) / len(p_recalls), 4),
        "avg_passage_mrr_at_5": round(sum(p_mrrs) / len(p_mrrs), 4),
        "avg_doc_mrr_at_5": round(sum(d_mrrs) / len(d_mrrs), 4),
    }
    return round(elapsed_ms, 2), round(peak_rss, 2), quality


def main() -> None:
    queries = [json.loads(line) for line in EVAL_QUERIES_PATH.open("r", encoding="utf-8")]
    refs_map = {
        r["query_id"]: r["relevant_passages"]
        for r in (json.loads(line) for line in EVAL_REFS_PATH.open("r", encoding="utf-8"))
    }
    pet_text = process_pdf_page(MATTER_A_DIR / "petition.pdf", 1, language="en").text
    q10_text = derive_petition_question(pet_text)

    engine = LegalSearchEngine.load()
    _ = engine.encoder.encode(["warmup"], normalize_embeddings=True)

    # Row 1: BEFORE — FP32 Cross-Encoder (max_length=320, bs=4, fp32 dense, uncached)
    reranker_fp32 = CrossEncoderReranker(ARTIFACTS_DIR / "models" / "reranker_pairwise_margin", max_length=320)
    before_times, before_peaks = [], []
    before_qual: dict[str, float] = {}
    for _ in range(5):
        ms, pk, q = _run_10_queries(engine, reranker_fp32, queries, q10_text, refs_map, batch_size=4, cache=None)
        before_times.append(ms)
        before_peaks.append(pk)
        before_qual = q

    # Row 2: AFTER — Single-variable PyTorch Dynamic INT8 Quantization (max_length=320, bs=4, fp32 dense, uncached)
    reranker_int8 = CrossEncoderReranker(ARTIFACTS_DIR / "models" / "reranker_pairwise_margin", max_length=320)
    reranker_int8.model = torch.ao.quantization.quantize_dynamic(
        reranker_int8.model, {torch.nn.Linear}, dtype=torch.qint8
    )
    after_times, after_peaks = [], []
    after_qual: dict[str, float] = {}
    for _ in range(5):
        ms, pk, q = _run_10_queries(engine, reranker_int8, queries, q10_text, refs_map, batch_size=4, cache=None)
        after_times.append(ms)
        after_peaks.append(pk)
        after_qual = q

    # Row 3: INT8 + Warm NamespaceCache (5 repeats; run 1 cold + runs 2-5 cached)
    cache = NamespaceCache()
    cached_times, cached_peaks = [], []
    cached_qual: dict[str, float] = {}
    for _ in range(5):
        ms, pk, q = _run_10_queries(
            engine,
            reranker_int8,
            queries,
            q10_text,
            refs_map,
            batch_size=4,
            cache=cache,
            matter_id="matter-a",
            version_hash="v1",
        )
        cached_times.append(ms)
        cached_peaks.append(pk)
        cached_qual = q

    before_mean = round(statistics.mean(before_times), 2)
    before_median = round(statistics.median(before_times), 2)
    after_mean = round(statistics.mean(after_times), 2)
    after_median = round(statistics.median(after_times), 2)
    int8_delta_pct = round(((before_mean - after_mean) / max(before_mean, 1e-6)) * 100.0, 1)
    quality_preserved = (
        before_qual["avg_passage_mrr_at_5"] == after_qual["avg_passage_mrr_at_5"]
        and before_qual["avg_doc_mrr_at_5"] == after_qual["avg_doc_mrr_at_5"]
    )
    decision = "KEEP" if (after_mean < before_mean and quality_preserved) else "REJECT (keep FP32 + NamespaceCache)"

    payload = {
        "operation": "Hybrid + Pairwise-Margin Reranker across Q01-Q10 (244 records / 1M words / 4,606 chunks)",
        "hardware": _hardware_info(),
        "repeats": 5,
        "before_fp32_uncached": {
            "run_latencies_ms": before_times,
            "mean_ms": before_mean,
            "median_ms": before_median,
            "peak_rss_mib": max(before_peaks),
            "quality": before_qual,
        },
        "after_int8_uncached": {
            "run_latencies_ms": after_times,
            "mean_ms": after_mean,
            "median_ms": after_median,
            "peak_rss_mib": max(after_peaks),
            "quality": after_qual,
        },
        "int8_plus_warm_namespace_cache": {
            "run_latencies_ms": cached_times,
            "cold_run1_ms": cached_times[0],
            "warm_cache_median_ms": round(statistics.median(cached_times[1:]), 2),
            "mean_ms": round(statistics.mean(cached_times), 2),
            "peak_rss_mib": max(cached_peaks),
            "cache_hits": cache.hits,
            "cache_misses": cache.misses,
            "quality": cached_qual,
        },
        "int8_mean_latency_reduction_pct": int8_delta_pct,
        "decision": decision,
        "scaling_analysis": (
            "At 10x-100x corpus size (46k-460k chunks), Cross-Encoder reranking on CPU remains O(top_k) per query, "
            "while full-corpus Dense numpy dot-product and BM25 scoring become the first bottlenecks (O(N_chunks)). "
            "A GPU accelerates batch corpus embedding and Cross-Encoder forward passes (5x-15x), whereas BM25 inverted-index lookups "
            "and NamespaceCache hits gain little from a GPU; at 100k+ chunks, an ANN index (FAISS IVF/HNSW) is needed."
        ),
    }
    out_path = ARTIFACTS_DIR / "task5_benchmark.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print("Saved", out_path)
    print(f"FP32 uncached: mean={before_mean}ms median={before_median}ms peak={max(before_peaks)}MiB qual={before_qual}")
    print(f"INT8 uncached: mean={after_mean}ms median={after_median}ms peak={max(after_peaks)}MiB qual={after_qual} ({int8_delta_pct}%)")
    print(f"INT8 + Cache : run1={cached_times[0]}ms warm_median={round(statistics.median(cached_times[1:]), 2)}ms | Decision={decision}")


if __name__ == "__main__":
    main()
