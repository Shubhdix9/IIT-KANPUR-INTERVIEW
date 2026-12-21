"""Headless Live Unseen Data Evaluator (Module + CLI) for Vaidh's frozen models."""

from __future__ import annotations

import argparse
import csv
import io
import json
import re
import time
from pathlib import Path
from typing import Any

import torch

from src.core.config import ARTIFACTS_DIR
from src.core.diagnostics import profile_step
from src.core.isolation import IsolationGuard
from src.ingestion.ner_extractor import extract_entities
from src.ingestion.pdf_processor import extract_critical_tokens, process_pdf_page
from src.ingestion.version_store import VersionStore, sha256_bytes
from src.reranker.rerank_model import CrossEncoderReranker
from src.retrieval.graph_rag import LegalKnowledgeGraph, select_graph_record_ids
from src.retrieval.qa_grounding import generate_cited_answer
from src.retrieval.search_engine import LegalSearchEngine
from src.review.account_compare import compare_accounts, extract_payment_account
from src.review.claim_checker import check_claim
from src.review.meeting_model import (
    ContextualMeetingClassifier,
    _extract_surrounding_turns,
    format_span_with_context,
    load_label_schema,
)
from src.review.minutes_engine import apply_chronological_state_tracker, _infer_deadline, _infer_owner


def _load_records_from_file(path: Path) -> list[dict[str, Any]]:
    suffix = path.suffix.lower()
    if suffix == ".jsonl":
        return [json.loads(line) for line in path.open("r", encoding="utf-8") if line.strip()]
    if suffix == ".csv":
        with path.open("r", encoding="utf-8", newline="") as fh:
            return [dict(row) for row in csv.DictReader(fh)]
    if suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        return data if isinstance(data, list) else [data]
    raise ValueError(f"Unsupported dataset format '{suffix}'. Expected .jsonl, .csv, or .json.")


# ---------------------------------------------------------------------------
# Mode 1: Unknown PDF (OCR + NER + Critical-Token Shield + Duplicate Check)
# ---------------------------------------------------------------------------
def evaluate_unseen_pdf(
    pdf_path: Path,
    page: int = 1,
    language: str = "en",
    force_ocr: bool = False,
    session_store: VersionStore | None = None,
    scope: str = "matter-a",
) -> dict[str, Any]:
    with profile_step("evaluate_unseen_pdf") as diag:
        ext = process_pdf_page(pdf_path, page_number=page, language=language, force_ocr=force_ocr)
        ents = extract_entities(ext.text)
        tokens = extract_critical_tokens(ext.text)
        file_sha = sha256_bytes(pdf_path.read_bytes())
        dup_info: dict[str, Any] = {"status": "unchecked"}
        if session_store is not None:
            _, dup_info = session_store.register_document(
                doc_id=f"unseen-{file_sha[:10]}",
                version_id="v1",
                scope=scope,
                file_path=pdf_path,
                extracted_text=ext.text,
            )
    if not diag["ok"]:
        return {"ok": False, "error": diag["diagnostic"]}
    return {
        "ok": True,
        "path": str(pdf_path),
        "page": page,
        "sha256": file_sha,
        "method_used": ext.method_used,
        "switch_reason": ext.switch_reason,
        "text": ext.text,
        "critical_tokens": tokens,
        "shield_warnings": ext.shield_warnings,
        "entities": [e.to_dict() for e in ents],
        "duplicate_check": dup_info,
        "diagnostic": diag["diagnostic"],
    }


# ---------------------------------------------------------------------------
# Mode 2: Unknown Queries (Single or Batch .jsonl/.csv)
# ---------------------------------------------------------------------------
def _parse_gold_doc_ids(row: dict[str, Any]) -> list[str]:
    for key in ("gold_doc_ids", "expected_doc_ids", "gold_doc_id", "expected_doc_id", "document_id"):
        val = row.get(key)
        if not val:
            continue
        if isinstance(val, list):
            return [str(x).strip() for x in val if str(x).strip()]
        if isinstance(val, str):
            return [x.strip() for x in re.split(r"[;,|]", val) if x.strip()]
    return []


def evaluate_unseen_queries(
    queries: list[dict[str, Any]],
    engine: LegalSearchEngine | None = None,
    reranker: CrossEncoderReranker | None = None,
    kg: LegalKnowledgeGraph | None = None,
    use_int8: bool = False,
    use_graph: bool = True,
    default_court: str | None = None,
    default_date_to: str | None = None,
) -> dict[str, Any]:
    with profile_step("evaluate_unseen_queries") as diag:
        eng = engine or LegalSearchEngine.load()
        rr = reranker or CrossEncoderReranker(ARTIFACTS_DIR / "models" / "reranker_pairwise_margin", max_length=320)
        if use_int8 and reranker is None:
            rr.model = torch.ao.quantization.quantize_dynamic(rr.model, {torch.nn.Linear}, dtype=torch.qint8)
        graph = kg or (LegalKnowledgeGraph.build(record_ids=select_graph_record_ids()) if use_graph else None)

        predictions: list[dict[str, Any]] = []
        recalls, mrrs = [], []

        for idx, qrow in enumerate(queries):
            q_text = str(qrow.get("question") or qrow.get("query") or "").strip()
            if not q_text:
                raise ValueError(f"Query row {idx} is missing 'question' / 'query' text.")
            qid = str(qrow.get("query_id") or f"UQ{idx + 1:02d}")
            court = qrow.get("court", default_court) or None
            date_to = qrow.get("decision_date_to", default_date_to) or None
            doc_type = qrow.get("document_type") or None

            t0 = time.perf_counter()
            pool = eng.search_hybrid(q_text, top_k=20, court=court, decision_date_to=date_to, document_type=doc_type)
            reranked = rr.rerank_hits(q_text, pool, method_label="hybrid+reranker")
            hits = [item["hit"] for item in reranked]

            trail_cards = []
            if use_graph and graph is not None:
                g_out = graph.expand_hits(q_text, hits, eng, court=court, decision_date_to=date_to, document_type=doc_type)
                hits = g_out["combined_hits"]
                trail_cards = g_out["trail_cards"]

            brief = generate_cited_answer(q_text, hits[:5])
            elapsed_ms = round((time.perf_counter() - t0) * 1000.0, 2)

            seen_docs: list[str] = []
            for h in hits:
                if h.document_id not in seen_docs:
                    seen_docs.append(h.document_id)
                if len(seen_docs) == 5:
                    break

            gold_docs = _parse_gold_doc_ids(qrow)
            row_metrics: dict[str, Any] | None = None
            if gold_docs:
                gold_set = set(gold_docs)
                doc_r5 = len(gold_set & set(seen_docs)) / len(gold_set)
                first_r = next((r + 1 for r, did in enumerate(seen_docs) if did in gold_set), None)
                doc_mrr5 = (1.0 / first_r) if first_r is not None else 0.0
                recalls.append(doc_r5)
                mrrs.append(doc_mrr5)
                row_metrics = {"doc_recall_at_5": round(doc_r5, 4), "doc_mrr_at_5": round(doc_mrr5, 4)}

            predictions.append(
                {
                    "query_id": qid,
                    "question": q_text,
                    "filters": {"court": court, "decision_date_to": date_to, "document_type": doc_type},
                    "latency_ms": elapsed_ms,
                    "answer_status": brief["status"],
                    "answer_text": brief["answer_text"],
                    "supporting_statements": brief["supporting_statements"],
                    "adverse_statements": brief["adverse_statements"],
                    "top5_doc_ids": seen_docs,
                    "top5_hits": [h.to_dict() for h in hits[:5]],
                    "trail_cards": trail_cards,
                    "metrics": row_metrics,
                }
            )

    if not diag["ok"]:
        return {"ok": False, "error": diag["diagnostic"]}

    auto_metrics = None
    if recalls:
        auto_metrics = {
            "labeled_queries": len(recalls),
            "avg_doc_recall_at_5": round(sum(recalls) / len(recalls), 4),
            "avg_doc_mrr_at_5": round(sum(mrrs) / len(mrrs), 4),
        }
    return {
        "ok": True,
        "count": len(predictions),
        "use_int8": use_int8,
        "use_graph": use_graph,
        "auto_metrics": auto_metrics,
        "predictions": predictions,
        "diagnostic": diag["diagnostic"],
    }


# ---------------------------------------------------------------------------
# Mode 3: Unknown PDF Pairs & Claim Checks (Single or Batch .jsonl/.csv)
# ---------------------------------------------------------------------------
def evaluate_unseen_pdf_pair(pdf_a: Path, pdf_b: Path) -> dict[str, Any]:
    with profile_step("evaluate_unseen_pdf_pair") as diag:
        ext_a = process_pdf_page(pdf_a, 1, language="en")
        ext_b = process_pdf_page(pdf_b, 1, language="en")
        acc_a = extract_payment_account(
            ext_a.text, pdf_a.stem, "v1", sha256_bytes(pdf_a.read_bytes()), party_role="petitioner"
        )
        acc_b = extract_payment_account(
            ext_b.text, pdf_b.stem, "v1", sha256_bytes(pdf_b.read_bytes()), party_role="respondent"
        )
        cmp_res = compare_accounts(acc_a, acc_b)
    if not diag["ok"]:
        return {"ok": False, "error": diag["diagnostic"]}
    return {"ok": True, "comparison": cmp_res, "diagnostic": diag["diagnostic"]}


def _normalize_gold_verdict(val: Any) -> str | None:
    if val is None or str(val).strip() == "":
        return None
    low = str(val).strip().lower()
    if low in {"supported", "supported_as_party_assertion", "1", "true", "yes"}:
        return "supported"
    if low in {"needs review", "needs_review", "uncertain"}:
        return "needs review"
    return "unsupported"


def evaluate_unseen_claims(
    rows: list[dict[str, Any]],
    active_matter_id: str = "matter-a",
) -> dict[str, Any]:
    with profile_step("evaluate_unseen_claims") as diag:
        guard = IsolationGuard(active_matter_id)
        preds: list[dict[str, Any]] = []
        correct = 0
        labeled_total = 0
        total_unsupported = 0
        false_acceptances = 0

        for idx, row in enumerate(rows):
            claim = str(row.get("claim") or "").strip()
            if not claim:
                raise ValueError(f"Claim row {idx} is missing 'claim'.")
            cited = row.get("cited_evidence")
            if not isinstance(cited, dict):
                cited = {
                    "document_id": row.get("document_id") or f"unseen-doc-{idx+1}",
                    "source_file": row.get("source_file") or f"data/matters/{active_matter_id}/unseen.pdf",
                    "exact_text": str(row.get("exact_text") or row.get("cited_passage") or row.get("passage") or ""),
                }
            cid = str(row.get("claim_id") or f"UC{idx+1:02d}")
            res = check_claim(claim, cited, active_matter_id=active_matter_id, guard=guard)

            gold_raw = row.get("expected_verdict") or row.get("reference_status") or row.get("label")
            gold = _normalize_gold_verdict(gold_raw)
            if gold is not None:
                labeled_total += 1
                if res["decision"] == gold:
                    correct += 1
                if gold == "unsupported":
                    total_unsupported += 1
                    if res["decision"] == "supported":
                        false_acceptances += 1

            preds.append(
                {
                    "claim_id": cid,
                    "claim": claim,
                    "cited_text": cited.get("exact_text", ""),
                    "predicted": res["decision"],
                    "expected": gold,
                    "reason": res["reason"],
                    "slot_diffs": res["slot_diffs"],
                    "permission_blocked": res["permission_blocked"],
                }
            )

    if not diag["ok"]:
        return {"ok": False, "error": diag["diagnostic"]}

    auto_metrics = None
    if labeled_total > 0:
        auto_metrics = {
            "labeled_claims": labeled_total,
            "accuracy": round(correct / labeled_total, 4),
            "false_acceptance_rate": round(false_acceptances / max(total_unsupported, 1), 4) if total_unsupported else 0.0,
        }
    return {
        "ok": True,
        "count": len(preds),
        "auto_metrics": auto_metrics,
        "predictions": preds,
        "diagnostic": diag["diagnostic"],
    }


# ---------------------------------------------------------------------------
# Mode 4: Unknown Meeting Transcript (.txt, .jsonl, or Raw Paste)
# ---------------------------------------------------------------------------
def _parse_meeting_input(
    text_or_path: str | Path,
    is_jsonl: bool = False,
) -> tuple[list[dict[str, Any]], str]:
    if isinstance(text_or_path, Path):
        raw = text_or_path.read_text(encoding="utf-8")
        is_jsonl = text_or_path.suffix.lower() == ".jsonl"
    else:
        raw = text_or_path

    if is_jsonl:
        lines = [json.loads(ln) for ln in raw.splitlines() if ln.strip()]
        # Support either meeting-level {"spans": [...]} or flat utterance rows {"speaker": ..., "text": ...}
        spans_out: list[dict[str, Any]] = []
        if lines and "spans" in lines[0]:
            for row in lines:
                spans_out.extend(row["spans"])
            full_text = "\n".join(f"{sp.get('speaker','Speaker')}: {sp['text']}" for sp in spans_out)
        else:
            cursor = 0
            parts = []
            for idx, row in enumerate(lines):
                spk = str(row.get("speaker") or "Speaker")
                txt = str(row.get("text") or "").strip()
                prefix = f"{spk}: "
                s_start = cursor + len(prefix)
                s_end = s_start + len(txt)
                parts.append(f"{prefix}{txt}")
                cursor += len(prefix) + len(txt) + 1
                spans_out.append(
                    {
                        "span_id": row.get("span_id") or f"U{idx+1:03d}",
                        "speaker": spk,
                        "text": txt,
                        "offset_start": s_start,
                        "offset_end": s_end,
                        "gold_label": row.get("label"),
                    }
                )
            full_text = "\n".join(parts)
        return spans_out, full_text

    # Raw .txt transcript: support `[HH:MM:SS] Speaker: Text` or `Speaker: Text` or plain sentences
    spans_out = []
    ts_pat = re.compile(r"^\[(?:\d{2}:)?\d{2}:\d{2}\]\s+([^:]+):\s*(.+)$")
    spk_pat = re.compile(r"^([A-Za-z][A-Za-z0-9_.\- ]{1,30}):\s*(.+)$")
    offset = 0
    for idx, line in enumerate(raw.splitlines()):
        stripped = line.strip()
        if stripped:
            m_ts = ts_pat.match(stripped)
            m_sp = spk_pat.match(stripped)
            if m_ts:
                spk, txt = m_ts.group(1).strip(), m_ts.group(2).strip()
            elif m_sp:
                spk, txt = m_sp.group(1).strip(), m_sp.group(2).strip()
            else:
                spk, txt = "Speaker", stripped
            s_start = offset + max(0, line.find(txt))
            s_end = s_start + len(txt)
            spans_out.append(
                {
                    "span_id": f"U{len(spans_out)+1:03d}",
                    "speaker": spk,
                    "text": txt,
                    "offset_start": s_start,
                    "offset_end": s_end,
                    "gold_label": None,
                }
            )
        offset += len(line) + 1
    return spans_out, raw


def evaluate_unseen_meeting(
    source: str | Path,
    is_jsonl: bool = False,
    clf: ContextualMeetingClassifier | None = None,
) -> dict[str, Any]:
    with profile_step("evaluate_unseen_meeting") as diag:
        label_names, name_to_id, id_to_name = load_label_schema()
        spans, full_text = _parse_meeting_input(source, is_jsonl=is_jsonl)
        if not spans:
            raise ValueError("No valid transcript utterances/spans found in meeting input.")

        model = clf or ContextualMeetingClassifier(ARTIFACTS_DIR / "models" / "meeting_classifier")
        examples: list[dict[str, Any]] = []
        n_spans = max(len(spans), 1)
        for idx, sp in enumerate(spans):
            prev_ctx, next_ctx = _extract_surrounding_turns(full_text, sp["offset_start"], sp["offset_end"])
            frac = idx / n_spans
            pos_b = "early" if frac < 0.33 else ("mid" if frac < 0.67 else "late")
            t_a, t_b = format_span_with_context(sp["speaker"], sp["text"], prev_ctx, next_ctx, pos_bucket=pos_b)
            examples.append({**sp, "input_a": t_a, "input_b": t_b})

        # Predict with probabilities
        model.model.eval()
        pred_ids: list[int] = []
        confidences: list[float] = []
        with torch.no_grad():
            for i in range(0, len(examples), 32):
                b = examples[i : i + 32]
                enc = model.tokenizer(
                    [x["input_a"] for x in b],
                    [x["input_b"] for x in b],
                    padding=True,
                    truncation=True,
                    max_length=model.max_length,
                    return_tensors="pt",
                )
                probs = torch.softmax(model.model(**enc).logits, dim=-1)
                vals, idxs = torch.max(probs, dim=-1)
                pred_ids.extend(int(x) for x in idxs.tolist())
                confidences.extend(round(float(x), 4) for x in vals.tolist())

        enriched: list[dict[str, Any]] = []
        for sp, pid, conf in zip(examples, pred_ids, confidences):
            enriched.append(
                {
                    "span_id": sp["span_id"],
                    "speaker": sp["speaker"],
                    "text": sp["text"],
                    "offset_start": sp["offset_start"],
                    "offset_end": sp["offset_end"],
                    "predicted_role": id_to_name[pid],
                    "confidence": conf,
                    "gold_label": sp.get("gold_label"),
                    "status": "active",
                    "superseded_by": None,
                }
            )

        apply_chronological_state_tracker(enriched, role_key="predicted_role")

        buckets: dict[str, list[dict[str, Any]]] = {
            "decisions": [],
            "revised_or_cancelled": [],
            "action_items": [],
            "risks": [],
            "tentative_needs_signoff": [],
            "material_statements": [],
            "scheduled_events_and_deadlines": [],
        }
        for idx, item in enumerate(enriched):
            role = item["predicted_role"]
            if item["status"] != "active":
                buckets["revised_or_cancelled"].append(item)
            elif role == "DECISION":
                buckets["decisions"].append(item)
            elif role == "ACTION_ITEM":
                owner = _infer_owner(item["text"], item["speaker"])
                deadline = _infer_deadline(item["text"], enriched[idx + 1 : idx + 3])
                buckets["action_items"].append({**item, "owner": owner, "deadline": deadline})
            elif role == "RISK":
                buckets["risks"].append(item)
            elif role in {"RECOMMENDATION", "OPEN_QUESTION"}:
                buckets["tentative_needs_signoff"].append(item)
            elif role == "FACT":
                buckets["material_statements"].append(item)
            elif role in {"SCHEDULED_EVENT", "DEADLINE"}:
                buckets["scheduled_events_and_deadlines"].append(item)

        # Auto Macro-F1 if gold labels are present
        labeled = [(sp["gold_label"], sp["predicted_role"]) for sp in enriched if sp.get("gold_label") in name_to_id]
        auto_metrics = None
        if labeled:
            y_t = [name_to_id[g] for g, _ in labeled]
            y_p = [name_to_id[p] for _, p in labeled]
            present_ids = sorted(set(y_t) | set(y_p))
            f1s = []
            for cid in present_ids:
                tp = sum(1 for t, p in zip(y_t, y_p) if t == cid and p == cid)
                fp = sum(1 for t, p in zip(y_t, y_p) if t != cid and p == cid)
                fn = sum(1 for t, p in zip(y_t, y_p) if t == cid and p != cid)
                pr = tp / (tp + fp) if (tp + fp) > 0 else 0.0
                rc = tp / (tp + fn) if (tp + fn) > 0 else 0.0
                f1s.append((2 * pr * rc / (pr + rc)) if (pr + rc) > 0 else 0.0)
            auto_metrics = {
                "labeled_spans": len(labeled),
                "macro_f1_present_classes": round(sum(f1s) / max(len(f1s), 1), 4),
                "accuracy": round(sum(1 for t, p in zip(y_t, y_p) if t == p) / len(labeled), 4),
            }

    if not diag["ok"]:
        return {"ok": False, "error": diag["diagnostic"]}
    return {
        "ok": True,
        "total_spans": len(enriched),
        "predictions": enriched,
        "minutes": buckets,
        "auto_metrics": auto_metrics,
        "diagnostic": diag["diagnostic"],
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Vaidh Live Unseen Data Evaluator CLI")
    parser.add_argument("--pdf", type=Path, help="Single unseen PDF to inspect")
    parser.add_argument("--page", type=int, default=1, help="1-indexed PDF page number")
    parser.add_argument("--lang", type=str, default="en", choices=["en", "hi"])
    parser.add_argument("--queries", type=Path, help="Path to unseen queries .jsonl/.csv")
    parser.add_argument("--query", type=str, help="Single unseen legal query string")
    parser.add_argument("--use-int8", action="store_true", help="Use dynamic INT8 quantized reranker")
    parser.add_argument("--no-graph", action="store_true", help="Disable GraphRAG expansion")
    parser.add_argument("--court", type=str, default=None)
    parser.add_argument("--decision-date-to", type=str, default=None)
    parser.add_argument("--compare-pdfs", nargs=2, type=Path, metavar=("PDF_A", "PDF_B"))
    parser.add_argument("--claims", type=Path, help="Path to unseen claims .jsonl/.csv")
    parser.add_argument("--meeting", type=Path, help="Path to unseen meeting .txt or .jsonl")
    parser.add_argument("--matter", type=str, default="matter-a", choices=["matter-a", "matter-b"])
    args = parser.parse_args()

    out: dict[str, Any] = {}
    if args.pdf:
        out["pdf"] = evaluate_unseen_pdf(args.pdf, page=args.page, language=args.lang, scope=args.matter)
    if args.queries or args.query:
        qrows = _load_records_from_file(args.queries) if args.queries else [{"query_id": "UQ01", "question": args.query}]
        out["queries"] = evaluate_unseen_queries(
            qrows,
            use_int8=args.use_int8,
            use_graph=not args.no_graph,
            default_court=args.court,
            default_date_to=args.decision_date_to,
        )
    if args.compare_pdfs:
        out["compare_pdfs"] = evaluate_unseen_pdf_pair(args.compare_pdfs[0], args.compare_pdfs[1])
    if args.claims:
        out["claims"] = evaluate_unseen_claims(_load_records_from_file(args.claims), active_matter_id=args.matter)
    if args.meeting:
        out["meeting"] = evaluate_unseen_meeting(args.meeting)

    print(json.dumps(out, indent=2, ensure_ascii=False))


if __name__ == "__main__":
    main()
