"""PDF extraction, Tesseract OCR (EN/HI), Negation & Number Shield, and visual page highlighting."""

from __future__ import annotations

import hashlib
import re
import shutil
import unicodedata
from dataclasses import dataclass, asdict
from pathlib import Path
from typing import Any

import fitz  # PyMuPDF
import numpy as np
from PIL import Image, ImageDraw

_EASYOCR_READERS: dict[tuple[str, ...], Any] = {}
_OCR_PAGE_BOXES_CACHE: dict[tuple[str, int], tuple[list[tuple[list[list[float]], str]], tuple[int, int]]] = {}


def _get_easyocr_reader(langs: tuple[str, ...]) -> Any:
    if langs not in _EASYOCR_READERS:
        import easyocr

        _EASYOCR_READERS[langs] = easyocr.Reader(list(langs), gpu=False, verbose=False)
    return _EASYOCR_READERS[langs]


DEVANAGARI_TO_ASCII_DIGITS = str.maketrans("०१२३४५६७८९", "0123456789")


def postprocess_legal_ocr_text(text: str, language: str) -> str:
    """Deterministic legal OCR post-processor: reading-order cleanup, Devanagari digits, and Hindi danda."""
    if language != "hi":
        return text
    out = text.translate(DEVANAGARI_TO_ASCII_DIGITS)
    # Fix common OCR 'O' inside numeric tokens (e.g., 2O26 -> 2026, 85,OO0 -> 85,000)
    out = re.sub(r"(?<=\d,)O(?=[\dO])", "0", out)
    out = re.sub(r"(?<=\d)O(?=[\dO])", "0", out)
    out = re.sub(r"(?<=0)O(?=[\d,])", "0", out)
    # Rejoin OCR-split Indian currency digit groups (e.g., "Rs. 7 85,000" -> "Rs. 7,85,000")
    out = re.sub(r"((?:INR|Rs[.:]?|₹)\s*\d{1,2})\s+(\d{2,3},\d{3})", r"\1,\2", out)
    # Replace pipe '|' or stray 'I' immediately after Devanagari text with Hindi danda '।'
    out = re.sub(r"([\u0900-\u097f0-9])\|", r"\1।", out)
    out = re.sub(r"([\u0900-\u097f])I(?=\s|$)", r"\1।", out)
    # Replace Devanagari visarga 'ः' used as colon before space/ASCII/digits
    out = re.sub(r"ः(?=\s*[A-Za-z0-9])", ":", out)
    return out


def _run_ocr_on_image(img: Image.Image, language: str) -> tuple[str, list[tuple[list[list[float]], str]]]:
    """Run EasyOCR (primary, EN+HI) or Tesseract (if binary present) on a PIL Image."""
    langs = ("hi", "en") if language == "hi" else ("en",)
    try:
        reader = _get_easyocr_reader(langs)
        arr = np.array(img.convert("RGB"))
        results = reader.readtext(arr, detail=1, paragraph=False)
        # Group detections into reading-order lines by vertical center (cy), then sort left-to-right (x0)
        enriched = []
        for bbox, text, _conf in results:
            y0 = float(bbox[0][1])
            y2 = float(bbox[2][1])
            x0 = float(bbox[0][0])
            cy = 0.5 * (y0 + y2)
            h = max(8.0, abs(y2 - y0))
            enriched.append((cy, x0, h, bbox, text))
        enriched.sort(key=lambda item: item[0])

        lines_boxes: list[list[tuple[float, float, str, list[list[float]]]]] = []
        for cy, x0, h, bbox, text in enriched:
            if not lines_boxes:
                lines_boxes.append([(x0, cy, text, bbox)])
                continue
            avg_cy = sum(it[1] for it in lines_boxes[-1]) / len(lines_boxes[-1])
            if abs(cy - avg_cy) <= max(14.0, 0.55 * h):
                lines_boxes[-1].append((x0, cy, text, bbox))
            else:
                lines_boxes.append([(x0, cy, text, bbox)])

        lines: list[str] = []
        sorted_boxes: list[tuple[list[list[float]], str]] = []
        for line in lines_boxes:
            line.sort(key=lambda it: it[0])
            lines.append(" ".join(it[2] for it in line))
            for it in line:
                sorted_boxes.append((it[3], it[2]))
        return "\n".join(lines), sorted_boxes
    except Exception:
        if shutil.which("tesseract"):
            import pytesseract

            tess_lang = "hin+eng" if language == "hi" else "eng"
            return pytesseract.image_to_string(img, lang=tess_lang), []
        raise


CRITICAL_NEGATION_RE = re.compile(
    r"\b(?:not|no|never|without|neither|nor|none|cannot)\b|नहीं|बिना|मत",
    re.IGNORECASE,
)
CRITICAL_AMOUNT_RE = re.compile(
    r"(?:INR|Rs[.:]?|₹|USD|EUR|GBP|\$|€|£)\s*\d+(?:,\d+)*(?:\.\d+)?|\b\d{1,3}(?:,\d{2,3})+(?:\.\d+)?\b",
    re.IGNORECASE,
)
CRITICAL_DATE_RE = re.compile(
    r"\b\d{1,2}\s+(?:January|February|March|April|May|June|July|August|September|October|November|December)\s+\d{4}\b|\b\d{1,2}/\d{1,2}/\d{4}\b|\b\d{4}-\d{2}-\d{2}\b",
    re.IGNORECASE,
)
CRITICAL_SECTION_RE = re.compile(r"\b(?:Section|Sec\.?|धारा)\s*\d+[A-Za-z]?\b", re.IGNORECASE)


def extract_critical_tokens(text: str) -> dict[str, list[str]]:
    """Extract legal meaning-flippers: negations, currency/amounts, dates, and section numbers."""
    return {
        "negations": CRITICAL_NEGATION_RE.findall(text),
        "amounts": CRITICAL_AMOUNT_RE.findall(text),
        "dates": CRITICAL_DATE_RE.findall(text),
        "sections": CRITICAL_SECTION_RE.findall(text),
    }


def _looks_corrupted(text: str, language: str) -> tuple[bool, str | None]:
    stripped = text.strip()
    if len(stripped) < 20:
        return True, "native_text_empty_or_too_short"
    if "\ufffd" in stripped:
        return True, "unicode_replacement_char_detected"
    if language == "hi":
        devanagari_chars = sum(1 for ch in stripped if "\u0900" <= ch <= "\u097f")
        if devanagari_chars < 5:
            return True, "missing_devanagari_glyphs_in_native_text"
    return False, None


def normalize_ocr_text(text: str) -> str:
    """Normalize Unicode NFC and collapse whitespace for CER comparison (never mutates raw)."""
    norm = unicodedata.normalize("NFC", text)
    lines = [re.sub(r"[ \t]+", " ", ln).strip() for ln in norm.splitlines()]
    return "\n".join(ln for ln in lines if ln)


def levenshtein_distance(a: str, b: str) -> int:
    """Memory-efficient Levenshtein edit distance at character level."""
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    if len(a) < len(b):
        a, b = b, a
    prev = list(range(len(b) + 1))
    for i, ca in enumerate(a, start=1):
        curr = [i]
        for j, cb in enumerate(b, start=1):
            cost = 0 if ca == cb else 1
            curr.append(min(curr[-1] + 1, prev[j] + 1, prev[j - 1] + cost))
        prev = curr
    return prev[-1]


def compute_cer(prediction: str, reference: str) -> dict[str, Any]:
    """Compute both raw and whitespace/NFC-normalized Character Error Rate (CER)."""
    raw_edits = levenshtein_distance(prediction, reference)
    raw_len = max(len(reference), 1)
    norm_pred = normalize_ocr_text(prediction)
    norm_ref = normalize_ocr_text(reference)
    norm_edits = levenshtein_distance(norm_pred, norm_ref)
    norm_len = max(len(norm_ref), 1)
    return {
        "raw_edits": raw_edits,
        "raw_ref_chars": len(reference),
        "raw_cer": round(raw_edits / raw_len, 4),
        "normalized_edits": norm_edits,
        "normalized_ref_chars": len(norm_ref),
        "normalized_cer": round(norm_edits / norm_len, 4),
    }


@dataclass
class PageExtractionResult:
    path: str
    page: int  # 1-indexed PDF viewer page
    language: str
    method_used: str  # "native" | "ocr"
    switch_reason: str | None
    text: str
    native_text: str
    ocr_text: str | None
    critical_tokens: dict[str, list[str]]
    shield_warnings: list[str]

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def process_pdf_page(
    pdf_path: Path,
    page_number: int,
    language: str = "en",
    force_ocr: bool = False,
    dpi: int = 300,
) -> PageExtractionResult:
    """Extract text from a 1-indexed PDF page using native text with OCR + Critical-Token Shield."""
    if not pdf_path.exists():
        raise FileNotFoundError(f"PDF not found: {pdf_path}")

    file_key = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]

    with fitz.open(pdf_path) as doc:
        if page_number < 1 or page_number > len(doc):
            raise IndexError(f"Page {page_number} out of range (1..{len(doc)}) for {pdf_path.name}")
        page = doc[page_number - 1]
        native_text = page.get_text("text") or ""

        corrupted, reason = _looks_corrupted(native_text, language)
        need_ocr = force_ocr or corrupted

        ocr_text: str | None = None
        if need_ocr:
            pix = page.get_pixmap(dpi=dpi)
            img = Image.frombytes("RGB", [pix.width, pix.height], pix.samples)
            ocr_text, ocr_boxes = _run_ocr_on_image(img, language)
            if len(_OCR_PAGE_BOXES_CACHE) >= 128:
                _OCR_PAGE_BOXES_CACHE.pop(next(iter(_OCR_PAGE_BOXES_CACHE)))
            _OCR_PAGE_BOXES_CACHE[(file_key, page_number)] = (ocr_boxes, img.size)

    if force_ocr:
        method_used = "ocr"
        switch_reason = "forced_ocr_for_scanned_page"
        chosen_text = postprocess_legal_ocr_text(ocr_text or "", language)
    elif corrupted:
        method_used = "ocr"
        switch_reason = reason
        chosen_text = postprocess_legal_ocr_text(ocr_text or "", language)
    else:
        method_used = "native"
        switch_reason = None
        chosen_text = native_text

    tokens = extract_critical_tokens(chosen_text)
    warnings: list[str] = []
    if ocr_text is not None and native_text.strip():
        nat_tokens = extract_critical_tokens(native_text)
        ocr_tokens = extract_critical_tokens(ocr_text)
        if len(nat_tokens["negations"]) != len(ocr_tokens["negations"]):
            warnings.append(
                f"Negation count mismatch between native ({len(nat_tokens['negations'])}) and OCR ({len(ocr_tokens['negations'])})"
            )
        if nat_tokens["amounts"] != ocr_tokens["amounts"]:
            warnings.append(
                f"Amount mismatch between native ({nat_tokens['amounts']}) and OCR ({ocr_tokens['amounts']})"
            )

    return PageExtractionResult(
        path=str(pdf_path),
        page=page_number,
        language=language,
        method_used=method_used,
        switch_reason=switch_reason,
        text=chosen_text,
        native_text=native_text,
        ocr_text=ocr_text,
        critical_tokens=tokens,
        shield_warnings=warnings,
    )


def render_highlighted_page(
    pdf_path: Path,
    page_number: int,
    phrases: list[str],
    dpi: int = 180,
) -> Image.Image:
    """Render a 1-indexed PDF page to PIL Image and draw yellow highlight boxes on matched phrases."""
    with fitz.open(pdf_path) as doc:
        page = doc[page_number - 1]
        scale = dpi / 72.0
        pix = page.get_pixmap(dpi=dpi)
        base = Image.frombytes("RGB", [pix.width, pix.height], pix.samples).convert("RGBA")
        overlay = Image.new("RGBA", base.size, (255, 255, 255, 0))
        draw = ImageDraw.Draw(overlay)

        matched_any = False
        for phrase in phrases:
            clean = phrase.strip()
            if not clean:
                continue
            rects = page.search_for(clean)
            for rect in rects:
                matched_any = True
                box = [rect.x0 * scale, rect.y0 * scale, rect.x1 * scale, rect.y1 * scale]
                draw.rectangle(box, fill=(255, 235, 59, 110), outline=(245, 158, 11, 220), width=2)

        # Fallback ONLY for scanned/corrupted image PDFs (never run OCR on native-text pages when a phrase is absent)
        if not matched_any and phrases:
            file_key = hashlib.sha256(pdf_path.read_bytes()).hexdigest()[:16]
            cached = _OCR_PAGE_BOXES_CACHE.get((file_key, page_number))
            if cached is not None or len((page.get_text("text") or "").strip()) < 20:
                if cached is not None:
                    ocr_boxes, (src_w, src_h) = cached
                    sx = base.width / max(src_w, 1)
                    sy = base.height / max(src_h, 1)
                else:
                    _, ocr_boxes = _run_ocr_on_image(base.convert("RGB"), language="en")
                    sx = sy = 1.0
                targets = {tok.lower().strip(".,:;()[]") for p in phrases for tok in p.split() if len(tok) > 2}
                for bbox, text in ocr_boxes:
                    words_in_box = {w.lower().strip(".,:;()[]") for w in text.split()}
                    if words_in_box & targets:
                        xs = [pt[0] * sx for pt in bbox]
                        ys = [pt[1] * sy for pt in bbox]
                        draw.rectangle(
                            [min(xs), min(ys), max(xs), max(ys)],
                            fill=(255, 235, 59, 110),
                            outline=(245, 158, 11, 220),
                            width=2,
                        )

        return Image.alpha_composite(base, overlay).convert("RGB")
