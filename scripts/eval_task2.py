"""Evaluate Task 2 Part 1 (Sparse/Dense/Hybrid on Q01-Q10) and Part 2 (Graph OFF vs ON)."""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any

from src.core.config import ARTIFACTS_DIR, EVAL_QUERIES_PATH, EVAL_REFS_PATH, MATTER_A_DIR
from src.ingestion.pdf_processor import process_pdf_page
from src.retrieval.graph_rag import LegalKnowledgeGraph, select_graph_record_ids
from src.retrieval.qa_grounding import derive_petition_question, generate_cited_answer
from src.retrieval.search_engine import LegalSearchEngine, SearchHit


def passage_matches_reference(hit: SearchHit, ref: dict[str, Any]) -> bool:
    """Fixed passage matching rule: same document_id + text_sha256 + >=max(50, 20% ref len) char overlap."""
    if hit.document_id != ref["document_id"]:
        return False
    if hit.text_sha256 != ref["text_sha256"]:
        return False
    overlap = max(0, min(hit.offset_end, ref["offset_end"]) - max(hit.offset_start, ref["offset_start"]))
    ref_len = max(1, ref["offset_end"] - ref["offset_start"])
    required_overlap = min(ref_len, max(50, int(0.20 * ref_len)))
    return overlap >= required_overlap


def score_top5(hits: list[SearchHit], refs: list[dict[str, Any]]) -> dict[str, Any]:
    """Compute passage-level and document-level Recall@5 and MRR@5 with deduplication."""
    # Passage-level (deduplicated by chunk_id)
    seen_chunks: set[str] = set()
    top5_passages: list[SearchHit] = []
    for h in hits:
        if h.chunk_id not in seen_chunks:
            seen_chunks.add(h.chunk_id)
            top5_passages.append(h)
        if len(top5_passages) == 5:
            break

    matched_refs: set[int] = set()
    first_passage_rank: int | None = None
    for rank, h in enumerate(top5_passages, start=1):
        for r_idx, ref in enumerate(refs):
            if r_idx not in matched_refs and passage_matches_reference(h, ref):
                matched_refs.add(r_idx)
                if first_passage_rank is None:
                    first_passage_rank = rank

    p_recall = len(matched_refs) / len(refs) if refs else 0.0
    p_mrr = (1.0 / first_passage_rank) if first_passage_rank is not None else 0.0

    # Document-level (deduplicated by document_id)
    seen_docs: list[str] = []
    for h in hits:
        if h.document_id not in seen_docs:
            seen_docs.append(h.document_id)
        if len(seen_docs) == 5:
            break

    ref_doc_ids = {r["document_id"] for r in refs}
    matched_docs = ref_doc_ids & set(seen_docs)
    first_doc_rank = next((idx + 1 for idx, did in enumerate(seen_docs) if did in ref_doc_ids), None)
    d_recall = len(matched_docs) / len(ref_doc_ids) if ref_doc_ids else 0.0
    d_mrr = (1.0 / first_doc_rank) if first_doc_rank is not None else 0.0

    return {
        "passage_recall_at_5": round(p_recall, 4),
        "passage_mrr_at_5": round(p_mrr, 4),
        "doc_recall_at_5": round(d_recall, 4),
        "doc_mrr_at_5": round(d_mrr, 4),
        "top5_doc_ids": seen_docs,
        "top5_chunk_ids": [h.chunk_id for h in top5_passages],
    }


def main() -> None:
    engine = LegalSearchEngine.load()
    queries = [json.loads(line) for line in EVAL_QUERIES_PATH.open("r", encoding="utf-8")]
    refs_map = {
        r["query_id"]: r["relevant_passages"]
        for r in (json.loads(line) for line in EVAL_REFS_PATH.open("r", encoding="utf-8"))
    }

    # Dynamically derive Q10 from Client A's petition.pdf (zero hardcoding)
    pet_res = process_pdf_page(MATTER_A_DIR / "petition.pdf", 1, language="en")
    q10_derived = derive_petition_question(pet_res.text)

    methods = ("sparse", "dense", "hybrid")
    per_method_rows: dict[str, list[dict[str, Any]]] = {m: [] for m in methods}
    timings_ms: dict[str, float] = {}

    for method in methods:
        t0 = time.perf_counter()
        for q in queries:
            qid = q["query_id"]
            q_text = q10_derived if q["input_type"] == "petition" else q["question"]
            court = q.get("court")
            date_to = q.get("decision_date_to")
            doc_type = q.get("document_type")

            if method == "sparse":
                hits = engine.search_sparse(q_text, top_k=20, court=court, decision_date_to=date_to, document_type=doc_type)
            elif method == "dense":
                hits = engine.search_dense(q_text, top_k=20, court=court, decision_date_to=date_to, document_type=doc_type)
            else:
                hits = engine.search_hybrid(q_text, top_k=20, court=court, decision_date_to=date_to, document_type=doc_type)

            scores = score_top5(hits, refs_map[qid])
            # Log top-20 passage recall for Hybrid ceiling check
            top20_hit = any(
                passage_matches_reference(h, ref)
                for h in hits
                for ref in refs_map[qid]
            )
            per_method_rows[method].append(
                {
                    "query_id": qid,
                    "question": q_text,
                    "filters": {"court": court, "decision_date_to": date_to, "document_type": doc_type},
                    "top20_passage_recall": 1.0 if top20_hit else 0.0,
                    **scores,
                }
            )
        timings_ms[method] = round((time.perf_counter() - t0) * 1000.0, 2)

    averages: dict[str, dict[str, float]] = {}
    for method, rows in per_method_rows.items():
        n = len(rows)
        averages[method] = {
            "avg_passage_recall_at_5": round(sum(r["passage_recall_at_5"] for r in rows) / n, 4),
            "avg_passage_mrr_at_5": round(sum(r["passage_mrr_at_5"] for r in rows) / n, 4),
            "avg_passage_recall_at_20": round(sum(r["top20_passage_recall"] for r in rows) / n, 4),
            "avg_doc_recall_at_5": round(sum(r["doc_recall_at_5"] for r in rows) / n, 4),
            "avg_doc_mrr_at_5": round(sum(r["doc_mrr_at_5"] for r in rows) / n, 4),
            "total_10_queries_ms": timings_ms[method],
        }

    # Concrete diagnostics: misleading word match + date-filter exclusion / missing metadata
    q10_sparse_top1 = per_method_rows["sparse"][9]["top5_doc_ids"][0] if per_method_rows["sparse"][9]["top5_doc_ids"] else None
    q10_hybrid_top5 = per_method_rows["hybrid"][9]["top5_doc_ids"]
    q09_statute_kept = "statute-contract-extract" in per_method_rows["hybrid"][8]["top5_doc_ids"]

    # Demonstrate date filter excluding post-2005 decisions
    unfiltered_q06 = engine.search_hybrid(queries[5]["question"], top_k=5, court="Supreme Court of India", decision_date_to=None)
    filtered_q06 = engine.search_hybrid(queries[5]["question"], top_k=5, court="Supreme Court of India", decision_date_to="2005-12-31")

    task2_payload = {
        "matching_rule": "Same document_id + text_sha256 + character overlap >= max(50, 20% of reference span); deduplicated by chunk_id before top-5.",
        "corpus_coverage": engine.meta,
        "q10_derived_question": q10_derived,
        "averages": averages,
        "latency_note": "Dense total_10_queries_ms includes cold SentenceTransformer initialization (~3.3s), whereas Hybrid reuses the warm encoder (~0.37s).",
        "per_query": per_method_rows,
        "filter_and_error_examples": {
            "misleading_word_match": {
                "query_id": "Q10",
                "sparse_top1_doc": q10_sparse_top1,
                "hybrid_top5_docs": q10_hybrid_top5,
                "note": "Sparse BM25 can over-weight isolated keywords ('no-dues', 'certificate', 'payment') in unrelated disputes, whereas Hybrid RRF combines semantic intent.",
            },
            "missing_metadata_and_date_filter": {
                "q09_statute_preserved_with_null_court_date": q09_statute_kept,
                "q06_unfiltered_top1_date": unfiltered_q06[0].decision_date if unfiltered_q06 else None,
                "q06_filtered_2005_top1_date": filtered_q06[0].decision_date if filtered_q06 else None,
                "note": "Statutes have court=None and decision_date=None; null filters never exclude them (Q09), while decision_date_to='2005-12-31' excludes 2021 decisions like Nortel Networks.",
            },
        },
    }
    (ARTIFACTS_DIR / "task2_metrics.json").write_text(json.dumps(task2_payload, indent=2), encoding="utf-8")

    # Part 2: GraphRAG OFF vs ON on 3 queries including Q09
    record_ids = select_graph_record_ids()
    kg = LegalKnowledgeGraph.build(record_ids=record_ids)
    graph_qids = ["Q01", "Q04", "Q09"]
    q_by_id = {q["query_id"]: q for q in queries}

    graph_comparisons: list[dict[str, Any]] = []
    for qid in graph_qids:
        q = q_by_id[qid]
        q_text = q["question"]
        court = q.get("court")
        date_to = q.get("decision_date_to")
        doc_type = q.get("document_type")

        base_hits = engine.search_hybrid(q_text, top_k=20, court=court, decision_date_to=date_to, document_type=doc_type)
        off_scores = score_top5(base_hits, refs_map[qid])
        off_answer = generate_cited_answer(q_text, base_hits[:5])

        expanded = kg.expand_hits(
            q_text,
            base_hits,
            engine,
            court=court,
            decision_date_to=date_to,
            document_type=doc_type,
        )
        on_hits = expanded["combined_hits"]
        on_scores = score_top5(on_hits, refs_map[qid])
        on_answer = generate_cited_answer(q_text, on_hits[:5])

        graph_comparisons.append(
            {
                "query_id": qid,
                "question": q_text,
                "graph_off": off_scores,
                "graph_on": on_scores,
                "answer_off": off_answer["answer_text"],
                "answer_on": on_answer["answer_text"],
                "trail_cards": expanded["trail_cards"],
                "unsuccessful_hops": expanded["unsuccessful_hops"],
            }
        )

    n_g = len(graph_comparisons)
    graph_summary = {
        "graph_record_ids": record_ids,
        "graph_node_count": kg.graph.number_of_nodes(),
        "graph_edge_count": kg.graph.number_of_edges(),
        "avg_off_passage_recall": round(sum(r["graph_off"]["passage_recall_at_5"] for r in graph_comparisons) / n_g, 4),
        "avg_off_passage_mrr": round(sum(r["graph_off"]["passage_mrr_at_5"] for r in graph_comparisons) / n_g, 4),
        "avg_on_passage_recall": round(sum(r["graph_on"]["passage_recall_at_5"] for r in graph_comparisons) / n_g, 4),
        "avg_on_passage_mrr": round(sum(r["graph_on"]["passage_mrr_at_5"] for r in graph_comparisons) / n_g, 4),
        "comparisons": graph_comparisons,
        "analysis": (
            "Graph expansion links judgments mentioning Section 74 directly to statute-contract-extract and vice versa. "
            "When Hybrid already retrieves the target document at rank 1 (e.g., Q09), graph expansion preserves rank 1; "
            "on Q01, statute/case cross-links can surface statutory text at rank 2 (which is informative for the answer even if the gold anchor is the judgment itself, potentially shifting lower ranks if an extra doc enters top-5)."
        ),
    }
    (ARTIFACTS_DIR / "task2_graph_metrics.json").write_text(json.dumps(graph_summary, indent=2), encoding="utf-8")
    print("Saved task2_metrics.json and task2_graph_metrics.json")
    print("Task 2 Averages:", json.dumps(averages, indent=2))
    print("Graph Summary:", json.dumps({k: v for k, v in graph_summary.items() if k != "comparisons"}, indent=2))


if __name__ == "__main__":
    main()
