"""Abstractive text summarization engine using DistilBART."""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from typing import Any, Callable

# Disable hf-xet transfer backend when unstable on some networks, increase timeouts,
# and silence Windows symlink warning.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("HF_HUB_DOWNLOAD_TIMEOUT", "120")
os.environ.setdefault("HF_HUB_ETAG_TIMEOUT", "60")

import torch
from transformers import AutoModelForSeq2SeqLM, AutoTokenizer

from utils.text_processor import (
    clean_text,
    compute_compression_percentage,
    count_words,
    create_overlapping_chunks,
    split_into_sentences,
)

MODEL_NAME = "sshleifer/distilbart-cnn-12-6"
SINGLE_PASS_TOKEN_LIMIT = 900
CHUNK_MAX_TOKENS = 850
CHUNK_OVERLAP_TOKENS = 100
MIN_INPUT_WORDS = 20

# Presets control target token bounds, relative input ratio, and beam length penalty.
SUMMARY_PRESETS: dict[str, dict[str, Any]] = {
    "Short": {
        "min_length": 25,
        "max_length": 65,
        "max_ratio": 0.50,
        "length_penalty": 1.0,
        "description": "Quick executive takeaway (~2–3 sentences).",
    },
    "Medium": {
        "min_length": 60,
        "max_length": 145,
        "max_ratio": 0.72,
        "length_penalty": 1.5,
        "description": "Balanced summary covering key points (~1–2 paragraphs).",
    },
    "Long": {
        "min_length": 120,
        "max_length": 270,
        "max_ratio": 0.90,
        "length_penalty": 2.0,
        "description": "Detailed summary preserving deeper context and nuances.",
    },
}


class InputValidationError(Exception):
    """Raised when user input does not meet minimum summarization criteria."""


class ModelLoadError(Exception):
    """Raised when the DistilBART model or tokenizer cannot be loaded."""


class SummarizationError(Exception):
    """Raised when model inference fails at runtime."""


@dataclass
class SummarizationResult:
    """Structured output returned by the summarization pipeline."""

    summary: str
    original_words: int
    summary_words: int
    compression_percentage: float
    input_tokens: int
    chunks_processed: int
    used_chunking: bool
    length_mode: str
    model_name: str
    device: str


ProgressCallback = Callable[[int, int, str], None]


def load_summarization_model(
    model_name: str = MODEL_NAME,
) -> tuple[Any, Any, str]:
    """Load and return (tokenizer, model, device_label) for DistilBART.

    Tries standard Hugging Face loading first, then falls back to local cache
    (local_files_only=True) if the user is offline after an earlier download.
    Raises ModelLoadError with an actionable message if loading fails.
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    try:
        try:
            tokenizer = AutoTokenizer.from_pretrained(model_name)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name)
        except Exception:
            tokenizer = AutoTokenizer.from_pretrained(model_name, local_files_only=True)
            model = AutoModelForSeq2SeqLM.from_pretrained(model_name, local_files_only=True)
        model.to(device)
        model.eval()
        return tokenizer, model, device
    except Exception as exc:
        raise ModelLoadError(
            f"Failed to load '{model_name}'. Verify internet connectivity for the "
            f"first-time download or check local Hugging Face cache. Details: {exc}"
        ) from exc


def _polish_summary_text(text: str) -> str:
    """Fix tokenizer punctuation spacing and trim incomplete trailing fragments."""
    polished = clean_text(text)
    # DistilBART BPE decoding often leaves spaces before punctuation ("word .").
    polished = re.sub(r"\s+([.,!?;:%])", r"\1", polished)
    polished = re.sub(r"\(\s+", "(", polished)
    polished = re.sub(r"\s+\)", ")", polished)

    # If generation stopped mid-sentence after producing at least one full sentence,
    # trim back to the last sentence-ending punctuation for clean readability.
    if polished and polished[-1] not in ".!?":
        last_end = max(polished.rfind("."), polished.rfind("!"), polished.rfind("?"))
        if last_end > 20:
            polished = polished[: last_end + 1].strip()
    return polished


def _generate_single_summary(
    text: str,
    tokenizer: Any,
    model: Any,
    device: str,
    min_length: int,
    max_length: int,
    length_penalty: float = 1.5,
    max_ratio: float = 0.8,
) -> str:
    """Run DistilBART sequence-to-sequence generation on a single bounded passage."""
    inputs = tokenizer(
        text,
        return_tensors="pt",
        max_length=1024,
        truncation=True,
    )
    input_token_count = int(inputs["input_ids"].shape[1])

    # Keep target lengths proportional when a passage/chunk is naturally short.
    effective_max = min(max_length, max(32, int(input_token_count * max_ratio)))
    effective_min = min(min_length, max(10, int(effective_max * 0.5)))
    if effective_min >= effective_max:
        effective_min = max(8, effective_max // 2)

    inputs = {key: value.to(device) for key, value in inputs.items()}

    with torch.no_grad():
        summary_ids = model.generate(
            **inputs,
            min_length=effective_min,
            max_length=effective_max,
            num_beams=4,
            length_penalty=length_penalty,
            no_repeat_ngram_size=3,
            early_stopping=True,
        )

    decoded = tokenizer.decode(summary_ids[0], skip_special_tokens=True).strip()
    if not decoded:
        raise SummarizationError(
            "Model inference completed but returned an empty summary."
        )
    return _polish_summary_text(decoded)


def _count_tokens_safely(text: str, tokenizer: Any) -> int:
    """Count total subword tokens sentence-by-sentence without triggering >1024 warnings."""
    sentences = split_into_sentences(text)
    if not sentences:
        return 0
    return sum(len(tokenizer.encode(sent, add_special_tokens=False)) for sent in sentences)


def summarize_text(
    text: str,
    length_mode: str = "Medium",
    tokenizer: Any | None = None,
    model: Any | None = None,
    device: str | None = None,
    progress_callback: ProgressCallback | None = None,
) -> SummarizationResult:
    """Validate input and generate an abstractive summary, chunking long documents.

    Long documents (> 900 tokens) are split into overlapping sentence-aware chunks,
    each chunk is summarized independently, and the intermediate summaries are
    synthesized in a combine-summary stage (recursively reduced if very long).
    """
    cleaned = clean_text(text)
    if not cleaned:
        raise InputValidationError(
            "Please enter or upload some text before generating a summary."
        )

    original_words = count_words(cleaned)
    if original_words < MIN_INPUT_WORDS:
        raise InputValidationError(
            f"Input text is too short ({original_words} words). Please provide at "
            f"least {MIN_INPUT_WORDS} words for a meaningful abstractive summary."
        )

    if length_mode not in SUMMARY_PRESETS:
        raise InputValidationError(
            f"Unsupported summary length '{length_mode}'. Choose from: "
            f"{', '.join(SUMMARY_PRESETS.keys())}."
        )

    preset = SUMMARY_PRESETS[length_mode]

    if tokenizer is None or model is None or device is None:
        tokenizer, model, device = load_summarization_model(MODEL_NAME)

    try:
        input_token_count = _count_tokens_safely(cleaned, tokenizer)

        if input_token_count <= SINGLE_PASS_TOKEN_LIMIT:
            if progress_callback:
                progress_callback(1, 2, "Analyzing text with DistilBART...")

            final_summary = _generate_single_summary(
                text=cleaned,
                tokenizer=tokenizer,
                model=model,
                device=device,
                min_length=preset["min_length"],
                max_length=preset["max_length"],
                length_penalty=preset["length_penalty"],
                max_ratio=preset["max_ratio"],
            )
            chunks_processed = 1
            used_chunking = False

            if progress_callback:
                progress_callback(2, 2, "Summary complete.")
        else:
            chunks = create_overlapping_chunks(
                cleaned,
                tokenizer=tokenizer,
                max_tokens=CHUNK_MAX_TOKENS,
                overlap_tokens=CHUNK_OVERLAP_TOKENS,
            )
            if not chunks:
                raise SummarizationError(
                    "Unable to partition the document into valid text chunks."
                )

            used_chunking = True
            chunks_processed = len(chunks)
            total_steps = chunks_processed + 1  # chunks + final combine stage

            chunk_summaries: list[str] = []
            # Keep rich intermediate chunk summaries so the combine stage can adapt to Short/Medium/Long.
            chunk_min = max(45, min(90, preset["min_length"]))
            chunk_max = max(130, min(200, preset["max_length"]))

            for idx, chunk in enumerate(chunks, start=1):
                if progress_callback:
                    progress_callback(
                        idx - 1,
                        total_steps,
                        f"Summarizing chunk {idx} of {chunks_processed}...",
                    )
                chunk_summary = _generate_single_summary(
                    text=chunk,
                    tokenizer=tokenizer,
                    model=model,
                    device=device,
                    min_length=chunk_min,
                    max_length=chunk_max,
                    length_penalty=1.5,
                    max_ratio=0.75,
                )
                chunk_summaries.append(chunk_summary)

            combined_text = clean_text(" ".join(chunk_summaries))

            # If an ultra-long document still yields > SINGLE_PASS_TOKEN_LIMIT,
            # perform hierarchical reduction passes before the final synthesis.
            while _count_tokens_safely(combined_text, tokenizer) > SINGLE_PASS_TOKEN_LIMIT:
                reduce_chunks = create_overlapping_chunks(
                    combined_text,
                    tokenizer=tokenizer,
                    max_tokens=CHUNK_MAX_TOKENS,
                    overlap_tokens=60,
                )
                if len(reduce_chunks) <= 1:
                    break
                reduced_parts = [
                    _generate_single_summary(
                        text=part,
                        tokenizer=tokenizer,
                        model=model,
                        device=device,
                        min_length=chunk_min,
                        max_length=chunk_max,
                        length_penalty=1.5,
                        max_ratio=0.75,
                    )
                    for part in reduce_chunks
                ]
                combined_text = clean_text(" ".join(reduced_parts))

            if progress_callback:
                progress_callback(
                    chunks_processed,
                    total_steps,
                    "Combining chunk summaries into final cohesive summary...",
                )

            final_summary = _generate_single_summary(
                text=combined_text,
                tokenizer=tokenizer,
                model=model,
                device=device,
                min_length=preset["min_length"],
                max_length=preset["max_length"],
                length_penalty=preset["length_penalty"],
                max_ratio=0.90 if length_mode == "Long" else preset["max_ratio"],
            )

            if progress_callback:
                progress_callback(total_steps, total_steps, "Summary complete.")

    except (InputValidationError, ModelLoadError, SummarizationError):
        raise
    except Exception as exc:
        raise SummarizationError(
            f"Runtime error during summarization inference: {exc}"
        ) from exc

    summary_words = count_words(final_summary)
    compression = compute_compression_percentage(original_words, summary_words)

    return SummarizationResult(
        summary=final_summary,
        original_words=original_words,
        summary_words=summary_words,
        compression_percentage=compression,
        input_tokens=input_token_count,
        chunks_processed=chunks_processed,
        used_chunking=used_chunking,
        length_mode=length_mode,
        model_name=MODEL_NAME,
        device=device,
    )
