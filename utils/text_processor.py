"""Text processing, document extraction, and overlapping chunking utilities."""

from __future__ import annotations

import io
import re
from typing import Any

import nltk
from pypdf import PdfReader


class DocumentExtractionError(Exception):
    """Raised when text cannot be extracted from an uploaded document."""


_NLTK_READY: bool | None = None


def ensure_nltk_punkt() -> bool:
    """Ensure NLTK sentence tokenizer data is available without crashing offline."""
    global _NLTK_READY
    if _NLTK_READY is not None:
        return _NLTK_READY

    for resource in ("tokenizers/punkt_tab/english", "tokenizers/punkt_tab", "tokenizers/punkt"):
        try:
            nltk.data.find(resource)
            _NLTK_READY = True
            return True
        except LookupError:
            continue

    # Attempt a quiet download once; fall back to regex splitting if offline.
    for package in ("punkt_tab", "punkt"):
        try:
            if nltk.download(package, quiet=True):
                _NLTK_READY = True
                return True
        except Exception:
            continue

    _NLTK_READY = False
    return False


def clean_text(text: str) -> str:
    """Normalize whitespace and strip control characters while keeping readability."""
    if not text:
        return ""

    # Remove null bytes and non-printable control chars (except newlines and tabs).
    cleaned = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", " ", text)
    # Collapse Windows/Mac line endings to Unix newlines.
    cleaned = cleaned.replace("\r\n", "\n").replace("\r", "\n")
    # Collapse excessive spaces/tabs on each line while preserving paragraph breaks.
    lines = [re.sub(r"[ \t]+", " ", line).strip() for line in cleaned.split("\n")]
    cleaned = "\n".join(lines)
    # Collapse 3+ consecutive newlines down to 2 (one blank line between paragraphs).
    cleaned = re.sub(r"\n{3,}", "\n\n", cleaned)
    return cleaned.strip()


def count_words(text: str) -> int:
    """Return the number of whitespace-separated words in the text."""
    if not text or not text.strip():
        return 0
    return len(re.findall(r"\S+", text))


def compute_compression_percentage(original_words: int, summary_words: int) -> float:
    """Compute how much shorter the summary is compared to the original text."""
    if original_words <= 0:
        return 0.0
    reduction = (1.0 - (summary_words / original_words)) * 100.0
    return round(max(0.0, min(100.0, reduction)), 1)


def extract_text_from_txt(file_bytes: bytes) -> str:
    """Decode text from an uploaded TXT file with common encoding fallbacks."""
    if not file_bytes:
        raise DocumentExtractionError("The uploaded TXT file is empty.")

    # Reject obvious binary payloads containing null bytes.
    if b"\x00" in file_bytes[:4096]:
        raise DocumentExtractionError(
            "The uploaded file appears to be binary rather than plain text."
        )

    decoded: str | None = None
    for encoding in ("utf-8-sig", "utf-8", "cp1252", "latin-1"):
        try:
            decoded = file_bytes.decode(encoding)
            break
        except UnicodeDecodeError:
            continue

    if decoded is None:
        raise DocumentExtractionError(
            "Unable to decode the TXT file using supported encodings (UTF-8 / Latin-1)."
        )

    cleaned = clean_text(decoded)
    if not cleaned:
        raise DocumentExtractionError("The uploaded TXT file contains no readable text.")
    return cleaned


def extract_text_from_pdf(file_bytes: bytes) -> tuple[str, int]:
    """Extract readable text and page count from an uploaded PDF file."""
    if not file_bytes:
        raise DocumentExtractionError("The uploaded PDF file is empty.")

    try:
        reader = PdfReader(io.BytesIO(file_bytes))
    except Exception as exc:
        raise DocumentExtractionError(
            f"Could not open the PDF file. It may be corrupted or invalid ({exc})."
        ) from exc

    if reader.is_encrypted:
        raise DocumentExtractionError(
            "The uploaded PDF is password-protected. Please upload an unlocked PDF."
        )

    page_count = len(reader.pages)
    if page_count == 0:
        raise DocumentExtractionError("The uploaded PDF contains zero pages.")

    extracted_pages: list[str] = []
    for page in reader.pages:
        try:
            page_text = page.extract_text() or ""
        except Exception:
            page_text = ""
        page_text = clean_text(page_text)
        if page_text:
            extracted_pages.append(page_text)

    combined = clean_text("\n\n".join(extracted_pages))
    if not combined:
        raise DocumentExtractionError(
            "No selectable text was found in the PDF. Scanned/image-only PDFs are not supported without OCR."
        )

    return combined, page_count


def split_into_sentences(text: str) -> list[str]:
    """Split text into sentences using NLTK with a reliable regex fallback."""
    cleaned = clean_text(text)
    if not cleaned:
        return []

    if ensure_nltk_punkt():
        try:
            sentences = nltk.sent_tokenize(cleaned)
            return [s.strip() for s in sentences if s.strip()]
        except Exception:
            pass

    # Fallback sentence splitter if NLTK data cannot be accessed.
    sentences = re.split(r"(?<=[.!?])\s+(?=[A-Z0-9\"'(\[])", cleaned)
    return [s.strip() for s in sentences if s.strip()]


def create_overlapping_chunks(
    text: str,
    tokenizer: Any,
    max_tokens: int = 850,
    overlap_tokens: int = 100,
) -> list[str]:
    """Split long text into token-bounded overlapping chunks along sentence boundaries.

    DistilBART supports up to 1024 input tokens. Keeping chunks around 850 tokens
    with ~100 overlapping tokens preserves context across boundaries and prevents
    silent truncation.
    """
    if max_tokens <= overlap_tokens:
        raise ValueError("max_tokens must be strictly greater than overlap_tokens.")

    sentences = split_into_sentences(text)
    if not sentences:
        return []

    # Pre-compute token IDs for each sentence; split huge single sentences if needed.
    sentence_token_pairs: list[tuple[str, list[int]]] = []
    for sentence in sentences:
        token_ids = tokenizer.encode(sentence, add_special_tokens=False)
        if len(token_ids) <= max_tokens:
            sentence_token_pairs.append((sentence, token_ids))
        else:
            step = max_tokens - overlap_tokens
            for start in range(0, len(token_ids), step):
                sub_ids = token_ids[start : start + max_tokens]
                sub_text = tokenizer.decode(sub_ids, skip_special_tokens=True).strip()
                if sub_text:
                    sentence_token_pairs.append((sub_text, sub_ids))
                if start + max_tokens >= len(token_ids):
                    break

    chunks: list[str] = []
    current_items: list[tuple[str, list[int]]] = []
    current_tokens = 0

    for sentence_text, token_ids in sentence_token_pairs:
        sent_len = len(token_ids)

        if current_items and current_tokens + sent_len > max_tokens:
            chunks.append(" ".join(item[0] for item in current_items))

            # Carry over trailing sentences up to overlap_tokens for continuity.
            overlap_items: list[tuple[str, list[int]]] = []
            overlap_len = 0
            for prev_text, prev_ids in reversed(current_items):
                if overlap_len + len(prev_ids) > overlap_tokens and overlap_items:
                    break
                if overlap_len + len(prev_ids) > max_tokens - sent_len:
                    break
                overlap_items.insert(0, (prev_text, prev_ids))
                overlap_len += len(prev_ids)

            current_items = overlap_items
            current_tokens = overlap_len

        current_items.append((sentence_text, token_ids))
        current_tokens += sent_len

    if current_items:
        chunks.append(" ".join(item[0] for item in current_items))

    return chunks
