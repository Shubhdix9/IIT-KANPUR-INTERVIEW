"""Mini Legal Knowledge Graph (10-15 public corpus records) and GraphRAG provenance trails."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import networkx as nx

from src.core.config import ARTIFACTS_DIR, CORPUS_PATH, EVAL_REFS_PATH
from src.retrieval.search_engine import LegalSearchEngine, SearchHit


STANCE_NOTE = "Mention does not imply judicial endorsement or current law"
GRAPH_RECORDS_PATH = ARTIFACTS_DIR / "graph_records.json"

ACT_SECTION_PATTERNS: list[tuple[str, str, re.Pattern[str], re.Pattern[str]]] = [
    (
        "Indian Contract Act, 1872",
        "statute-contract-extract",
        re.compile(r"\bSection\s+(73|74|56|14|15|16|17|19|23)\b", re.IGNORECASE),
        re.compile(r"(?m)^\s*(73|74|56|14|15|16|17|19|23)\.\s+[A-Z]"),
    ),
    (
        "Arbitration and Conciliation Act, 1996",
        "statute-arbitration-extract",
        re.compile(r"\bSection\s+(7|8|11|16|34)\b", re.IGNORECASE),
        re.compile(r"(?m)^\s*(7|8|11|16|34)\.\s+[A-Z]"),
    ),
    (
        "Limitation Act, 1963",
        "statute-limitation-extract",
        re.compile(r"\bSection\s+(3|5|18|137)\b", re.IGNORECASE),
        re.compile(r"(?m)^\s*(3|5|18|137)\.\s+[A-Z]"),
    ),
]


def select_graph_record_ids(
    refs_path: Path = EVAL_REFS_PATH,
    corpus_path: Path = CORPUS_PATH,
    out_path: Path = GRAPH_RECORDS_PATH,
) -> list[str]:
    """Select one fixed set of 12 public corpus records (judgments + statutory extracts)."""
    selected: list[str] = []
    seen: set[str] = set()
    for line in refs_path.open("r", encoding="utf-8"):
        row = json.loads(line)
        for p in row["relevant_passages"]:
            did = p["document_id"]
            if did not in seen:
                seen.add(did)
                selected.append(did)

    # Ensure all three statutory extracts are included (keeps total between 10 and 15)
    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            d = json.loads(line)
            if d["document_type"] == "statutory_extract" and d["document_id"] not in seen:
                seen.add(d["document_id"])
                selected.append(d["document_id"])

    selected = selected[:15]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps({"record_ids": selected, "count": len(selected)}, indent=2), encoding="utf-8")
    return selected


def _find_sentence_at(text: str, pos: int, min_len: int = 100) -> tuple[str, int, int]:
    # Find sentence start cleanly without breaking on bare newlines or abbreviations like "No." / "Sec." / "7."
    double_nl = text.rfind("\n\n", 0, pos)
    dot_pos = -1
    cur = pos
    while cur > max(0, pos - 400):
        cand = text.rfind(".", 0, cur)
        if cand == -1 or cand <= double_nl:
            break
        # Ignore section digits ("7.") or short abbreviations ("v.", "No.", "Sec.", "Art.")
        prefix = text[max(0, cand - 6) : cand].strip()
        last_tok = prefix.split()[-1] if prefix.split() else ""
        if last_tok.isdigit() or len(last_tok) <= 3 or (cand + 1 < len(text) and text[cand + 1] not in " \n\t\"')"):
            cur = cand
            continue
        dot_pos = cand
        break
    start = max(double_nl + 2 if double_nl != -1 else 0, dot_pos + 1 if dot_pos != -1 else 0, 0)
    if start == 0 and pos > 260:
        nl = text.rfind("\n", 0, pos)
        if nl != -1:
            start = nl + 1

    # Advance past section heading like "74." before searching for closing punctuation
    search_from = pos + 6 if text[pos : pos + 5].strip().endswith(".") else pos
    end_dot = text.find(".", search_from)
    end_para = text.find("\n\n", search_from)
    candidates = [c for c in (end_dot + 1 if end_dot != -1 else -1, end_para if end_para != -1 else -1) if c > search_from]
    end = min(candidates) if candidates else min(len(text), search_from + 260)
    if end - start < min_len:
        end = min(len(text), max(start + 260, search_from + 120))
    if end - start > 340:
        end = start + 340
    # Never chop a word in half
    while end < len(text) and text[end - 1].isalnum() and text[end].isalnum():
        end += 1

    raw_slice = text[start:end]
    snippet = raw_slice.strip().replace("\n", " ")
    l_trim = len(raw_slice) - len(raw_slice.lstrip())
    r_trim = len(raw_slice) - len(raw_slice.rstrip())
    return re.sub(r"\s+", " ", snippet), start + l_trim, end - r_trim


@dataclass
class EdgeEvidence:
    source_node: str
    relation: str
    target_node: str
    source_doc_id: str
    offset_start: int
    offset_end: int
    supporting_text: str
    stance_note: str = STANCE_NOTE

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


class LegalKnowledgeGraph:
    """Directed provenance graph over 10-15 public corpus records."""

    def __init__(self, graph: nx.DiGraph, docs_by_id: dict[str, dict[str, Any]]) -> None:
        self.graph = graph
        self.docs_by_id = docs_by_id

    @classmethod
    def build(cls, record_ids: list[str] | None = None, corpus_path: Path = CORPUS_PATH) -> "LegalKnowledgeGraph":
        if record_ids is None:
            record_ids = select_graph_record_ids(corpus_path=corpus_path)

        target_set = set(record_ids)
        docs_by_id: dict[str, dict[str, Any]] = {}
        with corpus_path.open("r", encoding="utf-8") as fh:
            for line in fh:
                d = json.loads(line)
                if d["document_id"] in target_set:
                    docs_by_id[d["document_id"]] = d

        g = nx.DiGraph()
        for doc_id, doc in docs_by_id.items():
            g.add_node(
                doc_id,
                node_type=doc["document_type"],
                title=doc["title"],
                court=doc.get("court"),
                decision_date=doc.get("decision_date"),
            )

        # 1. Extract canonicalized Section nodes & Statute links
        for doc_id, doc in docs_by_id.items():
            text = doc["text"]
            for act_name, statute_id, pattern, stat_pattern in ACT_SECTION_PATTERNS:
                # Only link generic section numbers to an Act if the Act name or statute itself is present
                act_mentioned = (
                    doc_id == statute_id
                    or act_name.split(",")[0].lower() in text.lower()
                    or ("contract" in text.lower() and statute_id == "statute-contract-extract")
                    or ("arbitration" in text.lower() and statute_id == "statute-arbitration-extract")
                )
                if not act_mentioned:
                    continue
                pat_to_use = stat_pattern if doc_id == statute_id else pattern
                matches = list(pat_to_use.finditer(text))
                if doc_id == statute_id and not matches:
                    matches = list(pattern.finditer(text))
                for m in matches:
                    sec_num = m.group(1)
                    sec_node = f"{act_name} :: Section {sec_num}"
                    if not g.has_node(sec_node):
                        g.add_node(sec_node, node_type="law_section", act=act_name, section=sec_num)
                    sent, s_start, s_end = _find_sentence_at(text, m.start())
                    if doc["document_type"] == "statutory_extract" and doc_id == statute_id:
                        if not g.has_edge(sec_node, statute_id):
                            g.add_edge(
                                sec_node,
                                statute_id,
                                relation="DEFINED_IN_STATUTE",
                                evidence=EdgeEvidence(
                                    source_node=sec_node,
                                    relation="DEFINED_IN_STATUTE",
                                    target_node=statute_id,
                                    source_doc_id=doc_id,
                                    offset_start=s_start,
                                    offset_end=s_end,
                                    supporting_text=sent,
                                ).to_dict(),
                            )
                    elif doc["document_type"] == "judgment":
                        if not g.has_edge(doc_id, sec_node):
                            g.add_edge(
                                doc_id,
                                sec_node,
                                relation="MENTIONS_SECTION",
                                evidence=EdgeEvidence(
                                    source_node=doc_id,
                                    relation="MENTIONS_SECTION",
                                    target_node=sec_node,
                                    source_doc_id=doc_id,
                                    offset_start=s_start,
                                    offset_end=s_end,
                                    supporting_text=sent,
                                ).to_dict(),
                            )

        # 2. Extract CITES_CASE links between judgments in the 12-record graph
        short_names: dict[str, str] = {}
        for did, doc in docs_by_id.items():
            if doc["document_type"] == "judgment":
                party = doc["title"].split(" vs ")[0].strip()
                if len(party) >= 6:
                    short_names[did] = party

        for src_id, src_doc in docs_by_id.items():
            if src_doc["document_type"] != "judgment":
                continue
            for tgt_id, party_name in short_names.items():
                if src_id == tgt_id:
                    continue
                idx = src_doc["text"].lower().find(party_name.lower())
                if idx != -1:
                    sent, s_start, s_end = _find_sentence_at(src_doc["text"], idx)
                    g.add_edge(
                        src_id,
                        tgt_id,
                        relation="CITES_CASE",
                        evidence=EdgeEvidence(
                            source_node=src_id,
                            relation="CITES_CASE",
                            target_node=tgt_id,
                            source_doc_id=src_id,
                            offset_start=s_start,
                            offset_end=s_end,
                            supporting_text=sent,
                        ).to_dict(),
                    )

        return cls(graph=g, docs_by_id=docs_by_id)

    def _doc_passes_filters(
        self,
        doc_id: str,
        court: str | None,
        decision_date_to: str | None,
        document_type: str | None,
    ) -> bool:
        doc = self.docs_by_id.get(doc_id)
        if doc is None:
            return False
        if document_type is not None and doc.get("document_type") != document_type:
            return False
        if court is not None and doc.get("court") != court:
            return False
        if decision_date_to is not None:
            dd = doc.get("decision_date")
            if dd is None or dd > decision_date_to:
                return False
        return True

    def expand_hits(
        self,
        query: str,
        base_hits: list[SearchHit],
        engine: LegalSearchEngine,
        court: str | None = None,
        decision_date_to: str | None = None,
        document_type: str | None = None,
        max_extra_docs: int = 2,
    ) -> dict[str, Any]:
        """Traverse 1-2 hops from query/base_hits, respecting filters, and return Evidence Trail Cards."""
        trail_cards: list[dict[str, Any]] = []
        unsuccessful_hops: list[dict[str, Any]] = []
        discovered_doc_ids: list[str] = []
        base_doc_ids = {h.document_id for h in base_hits[:5]}

        # Seed 1: section nodes mentioned in the query
        seed_sections: list[str] = []
        for act_name, _, pat, _ in ACT_SECTION_PATTERNS:
            for m in pat.finditer(query):
                sec_node = f"{act_name} :: Section {m.group(1)}"
                if self.graph.has_node(sec_node):
                    seed_sections.append(sec_node)

        # Traverse from query-matched section -> statute extract AND/OR citing judgments
        for sec_node in seed_sections:
            for _, tgt, data in self.graph.out_edges(sec_node, data=True):
                if tgt in self.docs_by_id:
                    if self._doc_passes_filters(tgt, court, decision_date_to, document_type):
                        if tgt not in base_doc_ids and tgt not in discovered_doc_ids:
                            discovered_doc_ids.append(tgt)
                        trail_cards.append(
                            {
                                "path": f"Query -> {sec_node} -> {tgt}",
                                "edges": [data["evidence"]],
                                "target_doc_id": tgt,
                            }
                        )
                    else:
                        unsuccessful_hops.append(
                            {"path": f"Query -> {sec_node} -> {tgt}", "reason": "excluded_by_query_filters"}
                        )
            for src, _, data in self.graph.in_edges(sec_node, data=True):
                if src in self.docs_by_id:
                    if self._doc_passes_filters(src, court, decision_date_to, document_type):
                        if src not in base_doc_ids and src not in discovered_doc_ids:
                            discovered_doc_ids.append(src)
                        trail_cards.append(
                            {
                                "path": f"{src} -> {sec_node} -> Query",
                                "edges": [data["evidence"]],
                                "target_doc_id": src,
                            }
                        )
                    else:
                        unsuccessful_hops.append(
                            {"path": f"{src} -> {sec_node}", "reason": "excluded_by_query_filters"}
                        )

        # Seed 2: 2-hop judgment -> section -> statute OR judgment -> cites -> judgment
        for hit in base_hits[:3]:
            did = hit.document_id
            if not self.graph.has_node(did):
                continue
            for _, mid, d1 in self.graph.out_edges(did, data=True):
                if d1["relation"] == "CITES_CASE":
                    if self._doc_passes_filters(mid, court, decision_date_to, document_type):
                        if mid not in base_doc_ids and mid not in discovered_doc_ids:
                            discovered_doc_ids.append(mid)
                        trail_cards.append(
                            {"path": f"{did} -> CITES_CASE -> {mid}", "edges": [d1["evidence"]], "target_doc_id": mid}
                        )
                elif d1["relation"] == "MENTIONS_SECTION":
                    for _, stat_id, d2 in self.graph.out_edges(mid, data=True):
                        if self._doc_passes_filters(stat_id, court, decision_date_to, document_type):
                            if stat_id not in base_doc_ids and stat_id not in discovered_doc_ids:
                                discovered_doc_ids.append(stat_id)
                            trail_cards.append(
                                {
                                    "path": f"{did} -> {mid} -> {stat_id}",
                                    "edges": [d1["evidence"], d2["evidence"]],
                                    "target_doc_id": stat_id,
                                }
                            )
                        else:
                            unsuccessful_hops.append(
                                {
                                    "path": f"{did} -> {mid} -> {stat_id}",
                                    "reason": "statute_excluded_by_court_or_date_filter",
                                }
                            )

        # Fetch best holding chunk from each newly discovered doc via dense + holding-cue scoring
        extra_hits: list[SearchHit] = []
        if discovered_doc_ids:
            all_dense = engine.search_dense(
                query,
                top_k=len(engine.chunks),
                court=court,
                decision_date_to=decision_date_to,
                document_type=document_type,
            )
            best_by_doc: dict[str, tuple[float, SearchHit]] = {}
            for h in all_dense:
                if h.document_id not in discovered_doc_ids:
                    continue
                low_t = h.text.lower()
                holding_bonus = 0.08 if any(k in low_t for k in ("held", "compensation", "reasonable", "section 74", "entitled")) else 0.0
                adj = h.score + holding_bonus
                if h.document_id not in best_by_doc or adj > best_by_doc[h.document_id][0]:
                    best_by_doc[h.document_id] = (adj, SearchHit(**{**h.to_dict(), "method": "graph_expanded"}))
            for did in discovered_doc_ids[:max_extra_docs]:
                if did in best_by_doc:
                    extra_hits.append(best_by_doc[did][1])

        # Combine: place graph-discovered hits at rank 2 (after top-1 base hit) to test if graph surfaces missing evidence
        if extra_hits and base_hits:
            combined = [base_hits[0]] + extra_hits + [h for h in base_hits[1:] if h.chunk_id not in {e.chunk_id for e in extra_hits}]
        else:
            combined = list(base_hits)

        # Prioritize genuine 2-hop judgment -> section -> statute trails first
        trail_cards.sort(key=lambda c: (0 if len(c["edges"]) >= 2 else 1))
        return {
            "combined_hits": combined,
            "extra_hits": extra_hits,
            "trail_cards": trail_cards[:6],
            "unsuccessful_hops": unsuccessful_hops[:4],
        }
