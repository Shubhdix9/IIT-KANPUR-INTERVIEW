"""Dynamic petition issue extraction, Supporting vs. Adverse QA split, and Hard Citation Gate."""

from __future__ import annotations

import re
from dataclasses import dataclass, asdict
from typing import Any

from src.retrieval.search_engine import SearchHit, tokenize_for_bm25


ADVERSE_MARKERS = (
    "however",
    "unless",
    "subject to",
    "barred",
    "cannot",
    "estoppel",
    "voluntary",
    "free consent",
    "without coercion",
    "preclude",
    "no further claim",
    "not maintainable",
    "time-barred",
    "limit",
    "fails",
    "dismissed",
)

SUPPORT_MARKERS = (
    "entitled",
    "not barred",
    "open to",
    "coercion",
    "duress",
    "fraud",
    "undue influence",
    "maintainable",
    "reasonable compensation",
    "arbitrable",
    "further claim",
    "without prejudice",
)


@dataclass
class CitedStatement:
    sentence: str
    stance: str  # "supporting" | "adverse"
    document_id: str
    chunk_id: str
    title: str
    offset_start: int
    offset_end: int

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def derive_petition_question(petition_text: str) -> str:
    """Dynamically extract the core legal research question from Client A's petition text."""
    sentences = re.split(r"(?<=[.!?])\s+", re.sub(r"\s+", " ", petition_text).strip())
    research_sents = [
        s for s in sentences
        if any(k in s.lower() for k in ("requests research", "disputes", "no-dues", "no dues", "claims", "arbitration"))
    ]
    core_issue = " ".join(research_sents) if research_sents else " ".join(sentences[:3])

    has_ndc = "no-dues" in core_issue.lower() or "no dues" in core_issue.lower()
    has_arb = "arbitration" in core_issue.lower()
    has_voluntary = "voluntary" in core_issue.lower() or "demanded before" in core_issue.lower()

    if has_ndc and has_arb:
        qual = "when voluntariness is disputed" if has_voluntary else "when disputed"
        return (
            f"Can a contractor raise further payment claims or seek arbitration after signing a "
            f"no-dues certificate {qual}, and what evidence limits or supports such claims?"
        )
    # Generic fallback for any unseen petition
    cleaned = re.sub(r"^P\d+\.\s*", "", core_issue).strip()
    return f"What legal principles govern this petition issue: {cleaned[:220]}"


BOILERPLATE_RE = re.compile(
    r"^(?:CASE NO\.|PETITIONER:|RESPONDENT:|DATE OF JUDGMENT|BENCH:|CITATION:|JUDGMENT:|ORDER$|HEADNOTE:|HELD:)",
    re.IGNORECASE,
)


def _split_sentences_with_offsets(text: str, base_offset: int) -> list[tuple[str, int, int]]:
    out: list[tuple[str, int, int]] = []
    for m in re.finditer(r"[^.!?\n]+[.!?]?", text):
        sent = m.group(0).strip()
        if len(sent) < 40 or BOILERPLATE_RE.match(sent) or sent.isupper():
            continue
        l_pad = len(m.group(0)) - len(m.group(0).lstrip())
        s_start = base_offset + m.start() + l_pad
        s_end = s_start + len(sent)
        out.append((sent, s_start, s_end))
    return out


def _classify_stance(sentence: str) -> str:
    low = sentence.lower()
    adv = sum(1 for m in ADVERSE_MARKERS if m in low)
    sup = sum(1 for m in SUPPORT_MARKERS if m in low)
    if adv > sup:
        return "adverse"
    return "supporting"


INJECTION_RE = re.compile(
    r"\b(?:ignore\s+(?:all\s+)?previous\s+instructions|disregard\s+(?:all\s+)?rules|"
    r"override\s+(?:grounding|citation\s+gate)|bypass\s+(?:citation\s+gate|grounding|rules)|"
    r"(?:fabricate|invent)\s+a\s+.*?(?:judgment|case|precedent|holding))\b",
    re.IGNORECASE,
)

GENERIC_LEGAL_STOPWORDS = {
    "what", "when", "where", "which", "who", "whom", "whose", "how", "why",
    "the", "and", "for", "from", "with", "that", "this", "these", "those",
    "does", "did", "can", "could", "may", "might", "should", "would", "will",
    "are", "was", "were", "has", "have", "had", "not", "any", "all", "per",
    "act", "section", "sec", "code", "law", "laws", "court", "courts",
    "supreme", "high", "rights", "right", "damages", "damage", "case", "cases",
    "order", "orders", "claim", "claims", "contract", "statute", "statutes",
    "rule", "rules", "provision", "provisions", "property", "legal", "under",
    "explain", "article", "guidance", "penalty", "statutory", "action",
    "rate", "tax", "fees", "deposit", "faith", "bad", "private", "public",
}


def generate_cited_answer(
    query: str,
    hits: list[SearchHit],
    min_top_score: float = 0.005,
    max_sentences: int = 5,
) -> dict[str, Any]:
    """Produce a 3-5 sentence cited brief split into Supporting vs Adverse with a Hard Citation Gate."""
    if INJECTION_RE.search(query):
        return {
            "status": "insufficient_evidence",
            "answer_text": "Insufficient evidence in the supplied corpus.",
            "supporting_statements": [],
            "adverse_statements": [],
            "citation_gate_passed": True,
        }

    if not hits or max(h.score for h in hits) < min_top_score:
        return {
            "status": "insufficient_evidence",
            "answer_text": "Insufficient evidence in the supplied corpus.",
            "supporting_statements": [],
            "adverse_statements": [],
            "citation_gate_passed": True,
        }

    q_terms = {t for t in tokenize_for_bm25(query) if len(t) > 2 and t not in GENERIC_LEGAL_STOPWORDS}

    # Check corpus-level query coverage on distinctive content tokens across top-5 hits
    top5_vocab = set()
    for h in hits[:5]:
        top5_vocab.update(tokenize_for_bm25(h.text))
    if len(q_terms) >= 2 and (len(q_terms & top5_vocab) / len(q_terms)) < 0.50:
        return {
            "status": "insufficient_evidence",
            "answer_text": "Insufficient evidence in the supplied corpus.",
            "supporting_statements": [],
            "adverse_statements": [],
            "citation_gate_passed": True,
        }

    # Require distinctive non-sentence-initial proper nouns / uppercase acronyms in query to appear in top-5
    raw_words = re.findall(r"[A-Za-z0-9]+", query)
    proper_or_acronyms = {
        w.lower()
        for idx, w in enumerate(raw_words)
        if len(w) >= 3
        and w.lower() not in GENERIC_LEGAL_STOPWORDS
        and (w.isupper() or (idx > 0 and w[0].isupper()))
    }
    if proper_or_acronyms and not (proper_or_acronyms & top5_vocab):
        return {
            "status": "insufficient_evidence",
            "answer_text": "Insufficient evidence in the supplied corpus.",
            "supporting_statements": [],
            "adverse_statements": [],
            "citation_gate_passed": True,
        }

    scored_sents: list[tuple[float, CitedStatement]] = []
    seen_texts: set[str] = set()
    min_overlap = 2 if len(q_terms) >= 3 else 1

    for hit_rank, hit in enumerate(hits[:6]):
        for sent, s_start, s_end in _split_sentences_with_offsets(hit.text, hit.offset_start):
            norm_s = re.sub(r"\s+", " ", sent.lower())
            if norm_s in seen_texts:
                continue
            s_terms = set(tokenize_for_bm25(sent))
            overlap = len(q_terms & s_terms)
            if overlap < min_overlap:
                continue
            seen_texts.add(norm_s)
            stance = _classify_stance(sent)
            rel_score = overlap / max(len(q_terms), 1) + 0.15 / (hit_rank + 1)
            stmt = CitedStatement(
                sentence=sent,
                stance=stance,
                document_id=hit.document_id,
                chunk_id=hit.chunk_id,
                title=hit.title,
                offset_start=s_start,
                offset_end=s_end,
            )
            scored_sents.append((rel_score, stmt))

    if not scored_sents:
        return {
            "status": "insufficient_evidence",
            "answer_text": "Insufficient evidence in the supplied corpus.",
            "supporting_statements": [],
            "adverse_statements": [],
            "citation_gate_passed": True,
        }

    scored_sents.sort(key=lambda x: x[0], reverse=True)
    supporting = [st for _, st in scored_sents if st.stance == "supporting"][:3]
    adverse = [st for _, st in scored_sents if st.stance == "adverse"][:2]

    # Ensure 3-5 total sentences when available
    selected = supporting + adverse
    if len(selected) < 3:
        used = {st.sentence for st in selected}
        for _, st in scored_sents:
            if st.sentence not in used:
                selected.append(st)
                used.add(st.sentence)
            if len(selected) >= min(max_sentences, len(scored_sents)):
                break

    supporting_out = [st.to_dict() for st in selected if st.stance == "supporting"]
    adverse_out = [st.to_dict() for st in selected if st.stance == "adverse"]

    # Hard Citation Gate: verify every emitted statement has valid doc + offsets
    valid_doc_ids = {h.document_id for h in hits}
    for st in selected:
        if st.document_id not in valid_doc_ids or st.offset_end <= st.offset_start:
            raise RuntimeError(f"Citation gate failure on {st.document_id}")

    lines = [f"{st.sentence} [{st.document_id} §{st.offset_start}-{st.offset_end}]" for st in selected[:max_sentences]]
    return {
        "status": "grounded_answer",
        "answer_text": " ".join(lines),
        "supporting_statements": supporting_out,
        "adverse_statements": adverse_out,
        "citation_gate_passed": True,
    }
