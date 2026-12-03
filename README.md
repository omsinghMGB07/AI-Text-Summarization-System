# AI Text Summarization System

**Project Title:** AI Text Summarization System  
**Developer:** Om Singh Chouhan  
**Program:** MCA Deep Learning & NLP Project  
**Primary Model:** `sshleifer/distilbart-cnn-12-6` (Hugging Face Transformers + PyTorch)  
**Web Framework:** Streamlit

---

## 1. Project Abstract

Modern digital workflows generate vast volumes of unstructured textual data across news articles, research papers, technical documentation, and business reports. Reading and extracting core insights manually from lengthy documents is slow and cognitively demanding.

The **AI Text Summarization System** is an end-to-end Natural Language Processing (NLP) and Deep Learning web application built with **Python**, **PyTorch**, **Hugging Face Transformers**, **NLTK**, and **Streamlit**. Powered by the pre-trained **DistilBART (`sshleifer/distilbart-cnn-12-6`)** sequence-to-sequence Transformer model, the application generates fluent, human-like **abstractive summaries** from raw pasted text as well as uploaded **PDF** and **TXT** documents.

Unlike naive implementations that silently truncate inputs beyond a model's 1,024-token limit, this system implements **sentence-aware overlapping chunking** paired with a **hierarchical Map-Reduce combine-summary stage**, ensuring full-document coverage, contextual continuity, transparent word/compression analytics, and graceful error handling.

---

## 2. Objectives

1. **Abstractive Summarization:** Generate concise, paraphrased summaries that capture key ideas while maintaining grammatical fluency.
2. **Customizable Summary Granularity:** Support **Short**, **Medium**, and **Long** summary modes tailored to quick takeaways or detailed reviews.
3. **Long-Document Support Without Silent Truncation:** Process multi-page articles and documents using overlapping token-bounded chunks and a final combine-summary stage.
4. **Multi-Format Document Ingestion:** Extract and clean text reliably from uploaded `.pdf` and `.txt` files.
5. **Interactive Analytics & Export:** Display Original vs. Summarized text side by side along with word counts, compression percentage, chunk counts, and `.txt` export.
6. **Production-Grade UX & Reliability:** Provide a responsive dark-navy/blue dashboard, cached model loading (`@st.cache_resource`), loading animations, input validation, and honest error reporting.

---

## 3. Methodology & Workflow

1. **Input Ingestion & Validation:**
   - Accepts pasted articles on the **Text Summarizer** page or `.pdf` / `.txt` uploads on the **Document Summarizer** page.
   - Normalizes whitespace, strips control characters, validates minimum word count (`>= 20` words), and detects encrypted, empty, or image-only PDFs.
2. **Sentence Tokenization & Token Budget Check:**
   - Uses NLTK sentence tokenization (`punkt_tab` / `punkt`, with a regex fallback) and the DistilBART tokenizer to measure exact token length.
3. **Adaptive Summarization Strategy:**
   - **Single-Pass Mode (`<= 900` tokens):** Passes the cleaned text directly into DistilBART with beam search (`num_beams=4`, `no_repeat_ngram_size=3`).
   - **Overlapping Chunking + Combine Stage (`> 900` tokens):**
     - Splits text along sentence boundaries into chunks of up to `850` tokens with `100`-token overlap across consecutive chunks.
     - Summarizes each chunk independently while updating live UI progress.
     - Combines intermediate chunk summaries (recursively reducing if an ultra-long document still exceeds `900` tokens) and runs a final synthesis pass at the user's chosen length preset (**Short**, **Medium**, or **Long**).
4. **Analytics & Export:**
   - Computes original word count, summary word count, and compression percentage:
     $$\text{Compression (\%)} = \left(1 - \frac{\text{Summary Words}}{\text{Original Words}}\right) \times 100$$
   - Renders side-by-side panels and provides a formatted `.txt` download.

---

## 4. System Architecture

```text
+-------------------------------------------------------------------+
|                     Streamlit Web Interface                       |
|  Home Dashboard | Text Summarizer | Document Summarizer | About   |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                   utils/text_processor.py                         |
|  - clean_text() & count_words()                                   |
|  - extract_text_from_pdf() (PyPDF) & extract_text_from_txt()      |
|  - split_into_sentences() (NLTK) & create_overlapping_chunks()    |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                    utils/summarizer.py                            |
|  - Cached load_summarization_model() -> sshleifer/distilbart-cnn  |
|  - Input validation & dynamic token bounds                        |
|  - Single-pass OR Map-Reduce overlapping chunk summarization      |
+---------------------------------+---------------------------------+
                                  |
                                  v
+-------------------------------------------------------------------+
|                  Output, Metrics & Export                         |
|  - Side-by-side Original vs. Summary                              |
|  - Word Counts, Compression %, Chunk Telemetry, .TXT Download     |
+-------------------------------------------------------------------+
```

### Project Directory Structure

```text
AI_Text_Summarization_System/
├── .streamlit/
│   └── config.toml          # Dark theme configuration
├── assets/
│   ├── architecture.svg     # End-to-end pipeline diagram
│   ├── logo.svg             # Application brand icon
│   └── styles.css           # Dark navy & blue gradient stylesheet
├── reports/
│   └── verification_report.md  # Automated test & verification log
├── utils/
│   ├── __init__.py
│   ├── summarizer.py        # DistilBART model loading & Map-Reduce inference
│   └── text_processor.py    # Cleaning, PDF/TXT extraction & overlapping chunker
├── app.py                   # Main Streamlit multipage dashboard
├── requirements.txt         # Python dependencies
└── README.md                # Full project documentation
```

---

## 5. Installation & Setup Instructions

### Prerequisites
- Python 3.10 or higher
- Internet connection on first run (to download `sshleifer/distilbart-cnn-12-6` weights ~1.2 GB from Hugging Face Hub, cached locally thereafter)

### Step-by-Step Installation

1. **Clone or open the project directory:**
   ```bash
   cd "d:\AI Text Summarization System"
   ```

2. **Create and activate a virtual environment (recommended):**
   ```bash
   python -m venv .venv
   # Windows PowerShell:
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux:
   source .venv/bin/activate
   ```

3. **Install required dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

4. **Launch the Streamlit web application:**
   ```bash
   streamlit run app.py
   ```

5. Open the local URL shown in the terminal (typically `http://localhost:8501`).

---

## 6. Future Enhancements

- **Multi-Model Selector:** Allow switching between DistilBART, PEGASUS (`google/pegasus-arxiv`), and FLAN-T5 for domain-specific summarization (scientific, legal, news).
- **OCR Support for Scanned PDFs:** Integrate Tesseract OCR or PaddleOCR to process image-only scanned PDF documents.
- **ROUGE Evaluation Module:** Add reference-summary comparison using ROUGE-1, ROUGE-2, and ROUGE-L metrics for academic benchmarking.
- **Keyword & Bullet-Point Mode:** Support structured executive bullet points and key-phrase extraction alongside paragraph summaries.
- **Multilingual Summarization:** Extend support to regional and international languages via mBART or mT5.

---

## 7. Viva Questions and Answers

### Q1. What is the difference between Extractive and Abstractive Text Summarization?
**Answer:** Extractive summarization selects and stitches together existing high-scoring sentences directly from the source text without modifying their wording (e.g., TextRank, LexRank). Abstractive summarization uses sequence-to-sequence deep learning models (like BART or T5) to understand context and generate new, paraphrased sentences that convey the essential meaning more concisely.

### Q2. Why did you choose `sshleifer/distilbart-cnn-12-6` over full BART-Large?
**Answer:** `facebook/bart-large-cnn` has 12 encoder and 12 decoder layers (~406M parameters), which requires higher memory and slower CPU inference. `sshleifer/distilbart-cnn-12-6` uses knowledge distillation to retain all 12 encoder layers while compressing the decoder to 6 layers (~306M parameters), providing significantly faster inference with minimal loss in ROUGE score quality—making it ideal for real-time web applications.

### Q3. How does the system handle documents longer than DistilBART's 1,024-token limit?
**Answer:** Instead of silently truncating text after 1,024 tokens, `utils/text_processor.py` splits the text along NLTK sentence boundaries into overlapping chunks (`max_tokens=850`, `overlap_tokens=100`). Each chunk is summarized separately (Map stage), and the resulting summaries are merged and synthesized in a final DistilBART combine-summary pass (Reduce stage), repeating recursively if needed.

### Q4. Why is overlapping used between consecutive chunks?
**Answer:** Hard cuts between chunks can sever context—such as pronouns referring to an entity named in the previous sentence or an argument spanning two paragraphs. A 100-token overlap preserves boundary context across chunks so each chunk remains coherent during summarization.

### Q5. What is Beam Search and why are `no_repeat_ngram_size=3` and `length_penalty` used?
**Answer:** Beam search (`num_beams=4`) explores the top-4 most probable token sequences simultaneously rather than greedily picking one token at a time, yielding more fluent summaries. Setting `no_repeat_ngram_size=3` prevents the decoder from looping on identical 3-word phrases, while `length_penalty` encourages appropriately concise or detailed output for Short, Medium, and Long modes.

### Q6. Why do you use `@st.cache_resource` in Streamlit?
**Answer:** Streamlit reruns the Python script on every user interaction (button click, slider change, page switch). Without caching, the ~1.2 GB DistilBART model would reload into memory on every click, causing severe delays and memory exhaustion. `@st.cache_resource` loads the tokenizer and model once and shares them across reruns and sessions.

### Q7. How is compression percentage calculated?
**Answer:** Compression percentage measures how much shorter the generated summary is compared to the original input:
`compression = (1 - summary_words / original_words) * 100`. For example, reducing a 500-word article to 100 words yields an 80.0% compression rate.

### Q8. How does your application handle PDF errors and edge cases?
**Answer:** Using `pypdf`, `extract_text_from_pdf()` checks for empty payloads, corrupted PDF structures, password-encrypted files, zero-page files, and scanned/image-only PDFs with no selectable text—raising descriptive `DocumentExtractionError` messages rather than crashing or producing hallucinated summaries.

### Q9. What happens if model downloading or inference fails?
**Answer:** Model loading and inference are wrapped in explicit `ModelLoadError` and `SummarizationError` handlers. The UI displays a clear error banner explaining the issue (such as missing internet connection on first run) and never fabricates or substitutes fake summaries.

### Q10. How is the codebase structured for maintainability?
**Answer:** The project follows separation of concerns: `utils/text_processor.py` handles pure NLP preprocessing and document extraction, `utils/summarizer.py` encapsulates model loading and Map-Reduce inference, `assets/` holds styling and vector visuals, and `app.py` focuses purely on Streamlit UI rendering and state management.
