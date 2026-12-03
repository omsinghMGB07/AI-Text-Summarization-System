# Verification Report — AI Text Summarization System

**Developer:** Om Singh Chouhan  
**Model Verified:** `sshleifer/distilbart-cnn-12-6` (CPU inference via PyTorch `2.15.0` & Transformers `5.25.1`)  
**Document Extraction:** `pypdf 7.2.0` & NLTK `3.10.4` (`punkt_tab` / `punkt`)  
**Web Framework:** Streamlit `1.59.2`

---

## 1. Functional & Model Verification Results

| Test Case | Input / Scenario | Observed Result |
| --- | --- | --- |
| **Short Paragraph (`Short` / `Medium` / `Long`)** | 47 words | Generated clean, complete-sentence summaries: `18w` (`61.7%` compression) for Short/Medium and `36w` (`23.4%` compression) for Long. |
| **Educational Content (`Short` / `Medium` / `Long`)** | 141 words (Photosynthesis) | Short: `41w` (`70.9%`), Medium: `47w` (`66.7%`), Long: `69w` (`51.1%`). Distinct length scaling verified. |
| **Research-Style Text** | 128 words (Transformer/DistilBART abstract + methodology) | `47w` (`63.3%` compression), single-pass inference. |
| **Long News Article (Chunking + Combine)** | 754 words (`1,044` subword tokens) | Partitioned into `2` overlapping sentence-aware chunks (`used_chunking=True`) and synthesized via combine-summary stage to `43w` (`94.3%` compression). |
| **TXT Document Extraction & Summarization** | UTF-8 `.txt` (`141` words) | Decoded cleanly via `extract_text_from_txt()`, summarized in `Short` mode to `41w` (`70.9%` compression). |
| **Multi-Page PDF Extraction & Summarization** | 2-page generated PDF (`377` words) | Extracted `2` pages cleanly via `extract_text_from_pdf()`, summarized in `Medium` mode to `66w` (`82.5%` compression). |
| **Input Validation & Error Handling** | Empty text, `< 20` words, invalid HF model ID, empty/binary TXT, corrupt PDF | Raised `InputValidationError`, `ModelLoadError`, and `DocumentExtractionError` cleanly without fabricating summaries. |

---

## 2. Streamlit UI & Live Server Verification

- **`AppTest` End-to-End UI Check:**
  - `Home Dashboard`: Rendered cleanly with zero exceptions.
  - `Text Summarizer`: Sample preset button + `Generate Summary` + side-by-side output + `.txt` download button executed cleanly with zero exceptions.
  - `Document Summarizer`: Rendered cleanly with zero exceptions.
  - `About Project`: Rendered cleanly with zero exceptions.
- **Live Server Probe:**
  - `streamlit run app.py --server.headless true --server.port 8511` responded `HTTP 200` (`ok`) on `/_stcore/health` and `HTTP 200` on `/`.
