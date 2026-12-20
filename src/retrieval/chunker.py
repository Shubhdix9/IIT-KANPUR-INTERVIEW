"""Corpus chunker preserving exact zero-based Unicode offsets and text_sha256."""

from __future__ import annotations

import json
import re
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

from src.core.config import CORPUS_PATH


@dataclass
class CorpusChunk:
    chunk_id: str
    document_id: str
    case_family_id: str
    document_type: str
    title: str
    court: str | None
    decision_date: str | None
    language: str
    text_sha256: str
    offset_start: int
    offset_end: int
    word_count: int
    text: str

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def _split_paragraphs_with_offsets(text: str) -> list[tuple[int, int, str]]:
    """Split text on blank lines while preserving exact zero-based character offsets."""
    spans: list[tuple[int, int, str]] = []
    pos = 0
    for m in re.finditer(r"\n\s*\n", text):
        end = m.start()
        seg = text[pos:end]
        if seg.strip():
            # Trim leading/trailing whitespace while keeping exact offsets
            l_trim = len(seg) - len(seg.lstrip())
            r_trim = len(seg) - len(seg.rstrip())
            spans.append((pos + l_trim, end - r_trim, text[pos + l_trim : end - r_trim]))
        pos = m.end()
    if pos < len(text):
        seg = text[pos:]
        if seg.strip():
            l_trim = len(seg) - len(seg.lstrip())
            r_trim = len(seg) - len(seg.rstrip())
            spans.append((pos + l_trim, len(text) - r_trim, text[pos + l_trim : len(text) - r_trim]))
    return spans


def chunk_document(
    record: dict[str, Any],
    max_words: int = 220,
    overlap_paragraphs: int = 1,
) -> list[CorpusChunk]:
    """Chunk a corpus record into paragraph-aligned passages with exact Unicode offsets."""
    full_text: str = record["text"]
    para_spans = _split_paragraphs_with_offsets(full_text)
    if not para_spans:
        return []

    chunks: list[CorpusChunk] = []
    idx = 0
    chunk_num = 0
    while idx < len(para_spans):
        start_char = para_spans[idx][0]
        end_char = para_spans[idx][1]
        words = len(para_spans[idx][2].split())
        j = idx + 1
        while j < len(para_spans):
            next_words = len(para_spans[j][2].split())
            if words + next_words > max_words:
                break
            words += next_words
            end_char = para_spans[j][1]
            j += 1

        chunk_text = full_text[start_char:end_char]
        chunks.append(
            CorpusChunk(
                chunk_id=f"{record['document_id']}::c{chunk_num:04d}",
                document_id=record["document_id"],
                case_family_id=record["case_family_id"],
                document_type=record["document_type"],
                title=record["title"],
                court=record.get("court"),
                decision_date=record.get("decision_date"),
                language=record.get("language", "en"),
                text_sha256=record["text_sha256"],
                offset_start=start_char,
                offset_end=end_char,
                word_count=len(chunk_text.split()),
                text=chunk_text,
            )
        )
        chunk_num += 1
        if j >= len(para_spans):
            break
        idx = max(idx + 1, j - overlap_paragraphs)

    return chunks


def load_and_chunk_corpus(
    corpus_path: Path = CORPUS_PATH,
    max_words: int = 220,
    overlap_paragraphs: int = 1,
) -> tuple[list[CorpusChunk], dict[str, Any]]:
    """Load all 244 corpus records without recleaning and return chunks + coverage stats."""
    chunks: list[CorpusChunk] = []
    doc_ids: set[str] = set()
    total_words = 0

    with corpus_path.open("r", encoding="utf-8") as fh:
        for line in fh:
            rec = json.loads(line)
            doc_ids.add(rec["document_id"])
            total_words += rec.get("word_count", len(rec["text"].split()))
            chunks.extend(chunk_document(rec, max_words=max_words, overlap_paragraphs=overlap_paragraphs))

    stats = {
        "total_records": len(doc_ids),
        "total_source_words": total_words,
        "total_chunks": len(chunks),
    }
    return chunks, stats
