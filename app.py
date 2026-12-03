"""AI Text Summarization System — Streamlit Web Application.

Project Title: AI Text Summarization System
Developer: Om Singh Chouhan
"""

from __future__ import annotations

import html
from pathlib import Path

import streamlit as st

from utils.summarizer import (
    MODEL_NAME,
    SUMMARY_PRESETS,
    InputValidationError,
    ModelLoadError,
    SummarizationError,
    SummarizationResult,
    load_summarization_model,
    summarize_text,
)
from utils.text_processor import (
    DocumentExtractionError,
    count_words,
    extract_text_from_pdf,
    extract_text_from_txt,
)

# Paths
BASE_DIR = Path(__file__).resolve().parent
ASSETS_DIR = BASE_DIR / "assets"
CSS_PATH = ASSETS_DIR / "styles.css"
LOGO_PATH = ASSETS_DIR / "logo.svg"
ARCH_PATH = ASSETS_DIR / "architecture.svg"

# Built-in sample texts so evaluators can test immediately
SAMPLE_ARTICLES: dict[str, str] = {
    "AI in Modern Healthcare": (
        "Artificial intelligence is rapidly transforming clinical workflows, diagnostic "
        "imaging, and personalized treatment planning across hospitals worldwide. Modern "
        "deep learning models trained on millions of anonymized radiology scans can now "
        "detect early-stage anomalies in chest X-rays, retinal photographs, and MRI "
        "volumes with accuracy comparable to experienced specialists. Rather than replacing "
        "physicians, these systems serve as decision-support assistants that prioritize "
        "urgent cases, reduce diagnostic fatigue, and highlight subtle regions of interest.\n\n"
        "Beyond medical imaging, natural language processing tools help clinicians extract "
        "structured insights from unstructured electronic health records and discharge "
        "summaries. Predictive analytics pipelines also identify patients at high risk "
        "of hospital readmission or sepsis hours before conventional warning signs appear. "
        "However, widespread clinical deployment still requires rigorous validation across "
        "diverse patient demographics, transparent model interpretability, strict patient "
        "privacy safeguards, and continuous post-deployment monitoring to prevent dataset "
        "drift and algorithmic bias."
    ),
    "Transformer Models & NLP": (
        "The introduction of the Transformer architecture revolutionized natural language "
        "processing by replacing sequential recurrence with self-attention mechanisms. "
        "Self-attention allows neural networks to weigh relationships between all words "
        "in a sequence simultaneously, capturing long-range dependencies while enabling "
        "massive parallelization during training on modern hardware.\n\n"
        "Encoder-decoder sequence-to-sequence models such as BART combine bidirectional "
        "context encoding with autoregressive text generation, making them exceptionally "
        "effective for abstractive text summarization. Unlike extractive methods that "
        "merely copy key sentences verbatim, abstractive models paraphrase, synthesize, "
        "and condense core concepts into fluent prose. DistilBART further improves "
        "practical usability by applying knowledge distillation to shrink the decoder "
        "depth, delivering strong summarization quality with substantially faster "
        "inference and lower memory requirements."
    ),
}

st.set_page_config(
    page_title="AI Text Summarization System",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)


def load_custom_styles() -> None:
    """Inject custom dark-navy/blue CSS styles from assets/styles.css."""
    if CSS_PATH.exists():
        css_text = CSS_PATH.read_text(encoding="utf-8")
        st.markdown(f"<style>{css_text}</style>", unsafe_allow_html=True)


@st.cache_resource(show_spinner=False)
def get_cached_model():
    """Load and cache the DistilBART tokenizer and model across reruns."""
    return load_summarization_model(MODEL_NAME)


def render_svg(svg_path: Path, width_px: int | None = None) -> None:
    """Safely render a local SVG file inside Streamlit."""
    if not svg_path.exists():
        return
    svg_content = svg_path.read_text(encoding="utf-8")
    style = f"width: {width_px}px; height: auto;" if width_px else "width: 100%; height: auto;"
    st.markdown(
        f'<div style="{style}">{svg_content}</div>',
        unsafe_allow_html=True,
    )


def format_download_txt(source_label: str, result: SummarizationResult) -> str:
    """Format the generated summary and metadata into a clean TXT export."""
    return (
        "AI TEXT SUMMARIZATION SYSTEM — GENERATED SUMMARY\n"
        "==================================================\n"
        f"Source: {source_label}\n"
        f"Summary Length Mode: {result.length_mode}\n"
        f"Model: {result.model_name}\n"
        f"Original Word Count: {result.original_words}\n"
        f"Summary Word Count: {result.summary_words}\n"
        f"Compression Percentage: {result.compression_percentage}%\n"
        f"Chunks Processed: {result.chunks_processed}\n"
        "==================================================\n\n"
        f"{result.summary}\n"
    )


def render_metrics_row(result: SummarizationResult) -> None:
    """Display word count, compression, and chunk metrics in styled cards."""
    col1, col2, col3, col4 = st.columns(4)

    cards = [
        (col1, "Original Words", f"{result.original_words:,}", f"{result.input_tokens:,} tokens"),
        (col2, "Summary Words", f"{result.summary_words:,}", f"{result.length_mode} mode"),
        (col3, "Compression", f"{result.compression_percentage:.1f}%", "Size reduction"),
        (
            col4,
            "Chunks Processed",
            f"{result.chunks_processed}",
            "Map-Reduce" if result.used_chunking else "Single Pass",
        ),
    ]

    for col, label, value, sub in cards:
        with col:
            st.markdown(
                f"""
                <div class="metric-card">
                    <div class="metric-label">{html.escape(label)}</div>
                    <div class="metric-value">{html.escape(value)}</div>
                    <div class="metric-sub">{html.escape(sub)}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )


def render_side_by_side(
    original_text: str,
    result: SummarizationResult,
    download_filename: str,
    source_label: str,
) -> None:
    """Render original text and generated summary side by side with download option."""
    render_metrics_row(result)
    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)

    left_col, right_col = st.columns(2, gap="large")

    with left_col:
        st.markdown(
            f"""
            <div class="panel-header">
                <span>📝 Original Text</span>
                <span class="pill-tag">{result.original_words:,} words</span>
            </div>
            <div class="panel-box">{html.escape(original_text)}</div>
            """,
            unsafe_allow_html=True,
        )

    with right_col:
        mode_badge = f"{result.summary_words:,} words • {result.length_mode}"
        st.markdown(
            f"""
            <div class="panel-header">
                <span>✨ AI-Generated Summary</span>
                <span class="pill-tag">{html.escape(mode_badge)}</span>
            </div>
            <div class="panel-box panel-summary">{html.escape(result.summary)}</div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("<div style='height: 0.9rem;'></div>", unsafe_allow_html=True)
    export_payload = format_download_txt(source_label, result)
    st.download_button(
        label="⬇️ Download Summary (.txt)",
        data=export_payload.encode("utf-8"),
        file_name=download_filename,
        mime="text/plain",
        use_container_width=False,
    )


def run_summarization_with_ui(
    text: str,
    length_mode: str,
) -> SummarizationResult | None:
    """Execute model loading + summarization with loading animation and error handling."""
    loader_placeholder = st.empty()
    progress_bar = st.progress(0, text="Preparing AI summarization pipeline...")

    def show_loader(message: str) -> None:
        loader_placeholder.markdown(
            f"""
            <div class="ai-loader-box">
                <div class="ai-pulse-dot"></div>
                <div>
                    <strong style="color:#f8fafc;">AI Engine Processing</strong><br/>
                    <span style="color:#cbd5e1; font-size:0.9rem;">{html.escape(message)}</span>
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

    try:
        show_loader(
            f"Loading DistilBART model ({MODEL_NAME}). First launch downloads model weights..."
        )
        progress_bar.progress(10, text="Loading DistilBART neural network...")
        tokenizer, model, device = get_cached_model()
        st.session_state["model_ready"] = True
        st.session_state["model_device"] = device

        def on_progress(step: int, total: int, message: str) -> None:
            pct = 15 + int((step / max(1, total)) * 85)
            pct = max(15, min(100, pct))
            show_loader(message)
            progress_bar.progress(pct, text=message)

        result = summarize_text(
            text=text,
            length_mode=length_mode,
            tokenizer=tokenizer,
            model=model,
            device=device,
            progress_callback=on_progress,
        )
        progress_bar.progress(100, text="Summary generated successfully.")
        loader_placeholder.empty()
        progress_bar.empty()
        return result

    except InputValidationError as exc:
        loader_placeholder.empty()
        progress_bar.empty()
        st.warning(f"⚠️ {exc}")
    except ModelLoadError as exc:
        loader_placeholder.empty()
        progress_bar.empty()
        st.error(f"❌ Model Loading Error: {exc}")
    except SummarizationError as exc:
        loader_placeholder.empty()
        progress_bar.empty()
        st.error(f"❌ Summarization Failed: {exc}")
    except Exception as exc:
        loader_placeholder.empty()
        progress_bar.empty()
        st.error(f"❌ Unexpected Error: {exc}")
    return None


def render_sidebar() -> str:
    """Render sidebar navigation and system status card."""
    with st.sidebar:
        logo_col, title_col = st.columns([1, 3])
        with logo_col:
            render_svg(LOGO_PATH, width_px=52)
        with title_col:
            st.markdown(
                """
                <div style="padding-top: 0.2rem;">
                    <div style="font-weight: 800; font-size: 1.05rem; color: #f8fafc;">AI Summarizer</div>
                    <div style="font-size: 0.78rem; color: #7dd3fc;">DistilBART Deep Learning</div>
                </div>
                """,
                unsafe_allow_html=True,
            )

        st.markdown("<div style='height: 0.6rem;'></div>", unsafe_allow_html=True)
        page = st.radio(
            "Navigation",
            [
                "🏠 Home Dashboard",
                "✍️ Text Summarizer",
                "📄 Document Summarizer",
                "ℹ️ About Project",
            ],
            label_visibility="collapsed",
        )

        st.markdown("---")
        model_ready = st.session_state.get("model_ready", False)
        device_label = st.session_state.get("model_device", "Auto (CPU/GPU)").upper()
        status_text = "Cached & Ready" if model_ready else "Loads on First Run"
        status_color = "#4ade80" if model_ready else "#38bdf8"

        st.markdown(
            f"""
            <div class="glass-card" style="padding: 1rem;">
                <div style="font-size: 0.76rem; color: #94a3b8; text-transform: uppercase; letter-spacing: 0.05em;">
                    Model Status
                </div>
                <div style="margin: 0.35rem 0; font-weight: 700; color: {status_color};">
                    ● {status_text}
                </div>
                <div style="font-size: 0.82rem; color: #cbd5e1; line-height: 1.5;">
                    <strong>Engine:</strong> sshleifer/distilbart-cnn-12-6<br/>
                    <strong>Compute:</strong> {html.escape(device_label)}<br/>
                    <strong>Chunking:</strong> Overlapping Map-Reduce
                </div>
            </div>
            """,
            unsafe_allow_html=True,
        )

        st.markdown(
            """
            <div style="font-size: 0.78rem; color: #94a3b8; text-align: center; margin-top: 0.5rem;">
                Developed by <strong style="color: #e2e8f0;">Om Singh Chouhan</strong><br/>
                MCA Deep Learning Project
            </div>
            """,
            unsafe_allow_html=True,
        )

    return page


def render_home_dashboard() -> None:
    """Render the Home Dashboard page."""
    st.markdown(
        """
        <div class="hero-card">
            <div class="hero-badge">NLP • TRANSFORMERS • PYTORCH • DISTILBART</div>
            <h1 class="hero-title">AI Text Summarization System</h1>
            <p class="hero-subtitle">
                Condense lengthy articles, academic papers, reports, and PDF/TXT documents into
                clear, fluent abstractive summaries powered by Hugging Face's
                <strong>DistilBART (sshleifer/distilbart-cnn-12-6)</strong> neural architecture —
                complete with overlapping chunk synthesis for long documents.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col1, col2, col3, col4 = st.columns(4, gap="medium")
    features = [
        (
            col1,
            "🧠 Abstractive AI",
            "Generates natural, paraphrased summaries using a sequence-to-sequence Transformer rather than copying sentences.",
        ),
        (
            col2,
            "🧩 Long-Doc Chunking",
            "Splits lengthy texts into sentence-aware overlapping chunks and runs a combine-summary stage without silent truncation.",
        ),
        (
            col3,
            "📄 PDF & TXT Ready",
            "Extracts clean text directly from multi-page PDF and TXT documents with encoding fallbacks and error checks.",
        ),
        (
            col4,
            "📊 Live Analytics",
            "Compares original vs. summarized text side by side with word counts, compression percentage, and .TXT export.",
        ),
    ]
    for col, title, desc in features:
        with col:
            st.markdown(
                f"""
                <div class="glass-card">
                    <h4>{title}</h4>
                    <p>{desc}</p>
                </div>
                """,
                unsafe_allow_html=True,
            )

    st.markdown("### 🔄 End-to-End Summarization Pipeline")
    render_svg(ARCH_PATH)

    st.markdown("<div style='height: 1rem;'></div>", unsafe_allow_html=True)
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown(
            """
            <div class="glass-card">
                <h3>🚀 How to Get Started</h3>
                <ul>
                    <li><strong>Text Summarizer:</strong> Paste any news article, essay, or research abstract (or load a sample), select <em>Short</em>, <em>Medium</em>, or <em>Long</em>, and click <strong>Generate Summary</strong>.</li>
                    <li><strong>Document Summarizer:</strong> Upload a <code>.pdf</code> or <code>.txt</code> file to extract its text automatically and generate a downloadable summary.</li>
                    <li><strong>About Project:</strong> Review the methodology, architecture, and technical specifications.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with right:
        st.markdown(
            """
            <div class="glass-card">
                <h3>🛠️ Technology Stack</h3>
                <ul>
                    <li><strong>Frontend UI:</strong> Streamlit with custom dark navy &amp; blue theme</li>
                    <li><strong>Deep Learning:</strong> PyTorch + Hugging Face Transformers</li>
                    <li><strong>Model:</strong> <code>sshleifer/distilbart-cnn-12-6</code></li>
                    <li><strong>NLP &amp; Docs:</strong> NLTK sentence tokenization &amp; PyPDF extraction</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )


def render_text_summarizer() -> None:
    """Render the interactive Text Summarizer page."""
    st.markdown(
        """
        <div class="hero-card" style="padding: 1.4rem 1.8rem;">
            <div class="hero-badge">TEXT SUMMARIZER</div>
            <h2 style="margin: 0 0 0.3rem 0; color: #f8fafc;">✍️ Summarize Articles &amp; Paragraphs</h2>
            <p class="hero-subtitle">
                Paste long articles, educational notes, or research paragraphs below and choose your preferred summary length.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    if "text_input_area" not in st.session_state:
        st.session_state["text_input_area"] = ""

    # Quick sample buttons for convenient testing
    sample_cols = st.columns([1.3, 1.3, 0.9, 2.5])
    with sample_cols[0]:
        if st.button("📰 Sample: AI Healthcare", use_container_width=True):
            st.session_state["text_input_area"] = SAMPLE_ARTICLES["AI in Modern Healthcare"]
    with sample_cols[1]:
        if st.button("🤖 Sample: Transformers", use_container_width=True):
            st.session_state["text_input_area"] = SAMPLE_ARTICLES["Transformer Models & NLP"]
    with sample_cols[2]:
        if st.button("🗑️ Clear", use_container_width=True):
            st.session_state["text_input_area"] = ""
            st.session_state.pop("text_summary_result", None)
            st.session_state.pop("text_summary_source", None)

    user_text = st.text_area(
        "Input Article or Paragraph",
        key="text_input_area",
        height=240,
        placeholder="Paste your article, essay, research text, or notes here (minimum 20 words)...",
    )

    live_words = count_words(user_text)
    live_chars = len(user_text.strip())
    st.caption(f"Live input statistics: **{live_words:,} words** | **{live_chars:,} characters**")

    ctrl_col1, ctrl_col2 = st.columns([2, 1], gap="large")
    with ctrl_col1:
        length_mode = st.radio(
            "Select Summary Length",
            options=list(SUMMARY_PRESETS.keys()),
            index=1,
            horizontal=True,
        )
        st.caption(f"ℹ️ {SUMMARY_PRESETS[length_mode]['description']}")

    with ctrl_col2:
        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
        generate_clicked = st.button(
            "⚡ Generate Summary",
            type="primary",
            use_container_width=True,
        )

    if generate_clicked:
        result = run_summarization_with_ui(user_text, length_mode)
        if result is not None:
            st.session_state["text_summary_result"] = result
            st.session_state["text_summary_source"] = user_text

    if "text_summary_result" in st.session_state and "text_summary_source" in st.session_state:
        st.markdown("---")
        render_side_by_side(
            original_text=st.session_state["text_summary_source"],
            result=st.session_state["text_summary_result"],
            download_filename="ai_text_summary.txt",
            source_label="Pasted Text Input",
        )


def render_document_summarizer() -> None:
    """Render the PDF & TXT Document Summarizer page."""
    st.markdown(
        """
        <div class="hero-card" style="padding: 1.4rem 1.8rem;">
            <div class="hero-badge">DOCUMENT SUMMARIZER</div>
            <h2 style="margin: 0 0 0.3rem 0; color: #f8fafc;">📄 Summarize PDF &amp; TXT Documents</h2>
            <p class="hero-subtitle">
                Upload a PDF or TXT document. Long multi-page documents are automatically split into overlapping chunks and synthesized.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    uploaded_file = st.file_uploader(
        "Upload a PDF or TXT document",
        type=["pdf", "txt"],
        help="Supported formats: text-based .pdf and UTF-8 / Latin-1 .txt files.",
    )

    if uploaded_file is None:
        st.info("👆 Upload a `.pdf` or `.txt` file to extract text and generate a summary.")
        return

    file_bytes = uploaded_file.getvalue()
    file_name = uploaded_file.name
    file_ext = Path(file_name).suffix.lower()

    # Extract text only when a new file is uploaded to avoid repeated parsing
    cached_key = f"{file_name}:{len(file_bytes)}"
    if st.session_state.get("doc_cache_key") != cached_key:
        try:
            if file_ext == ".pdf":
                extracted_text, page_count = extract_text_from_pdf(file_bytes)
            elif file_ext == ".txt":
                extracted_text = extract_text_from_txt(file_bytes)
                page_count = 1
            else:
                st.error("❌ Unsupported file format. Please upload a .pdf or .txt file.")
                return

            st.session_state["doc_cache_key"] = cached_key
            st.session_state["doc_extracted_text"] = extracted_text
            st.session_state["doc_page_count"] = page_count
            st.session_state.pop("doc_summary_result", None)
        except DocumentExtractionError as exc:
            st.error(f"❌ Document Extraction Error: {exc}")
            return
        except Exception as exc:
            st.error(f"❌ Failed to read document '{file_name}': {exc}")
            return

    extracted_text = st.session_state["doc_extracted_text"]
    page_count = st.session_state["doc_page_count"]
    extracted_words = count_words(extracted_text)

    st.success(
        f"✅ Loaded **{file_name}** ({len(file_bytes) / 1024:.1f} KB • "
        f"{page_count} page{'s' if page_count != 1 else ''} • "
        f"{extracted_words:,} words extracted)"
    )

    with st.expander("👁️ Preview Extracted Document Text", expanded=False):
        st.text_area(
            "Extracted Content",
            value=extracted_text,
            height=220,
            disabled=True,
            label_visibility="collapsed",
        )

    ctrl_col1, ctrl_col2 = st.columns([2, 1], gap="large")
    with ctrl_col1:
        length_mode = st.radio(
            "Select Summary Length",
            options=list(SUMMARY_PRESETS.keys()),
            index=1,
            horizontal=True,
            key="doc_length_mode",
        )
        st.caption(f"ℹ️ {SUMMARY_PRESETS[length_mode]['description']}")

    with ctrl_col2:
        st.markdown("<div style='height: 0.45rem;'></div>", unsafe_allow_html=True)
        summarize_doc_clicked = st.button(
            "⚡ Generate Document Summary",
            type="primary",
            use_container_width=True,
        )

    if summarize_doc_clicked:
        result = run_summarization_with_ui(extracted_text, length_mode)
        if result is not None:
            st.session_state["doc_summary_result"] = result

    if "doc_summary_result" in st.session_state:
        st.markdown("---")
        output_filename = f"{Path(file_name).stem}_summary.txt"
        render_side_by_side(
            original_text=extracted_text,
            result=st.session_state["doc_summary_result"],
            download_filename=output_filename,
            source_label=f"Document ({file_name})",
        )


def render_about_project() -> None:
    """Render the About Project page with abstract, methodology, and specs."""
    st.markdown(
        """
        <div class="hero-card" style="padding: 1.5rem 1.9rem;">
            <div class="hero-badge">PROJECT OVERVIEW &amp; METHODOLOGY</div>
            <h2 style="margin: 0 0 0.35rem 0; color: #f8fafc;">ℹ️ About AI Text Summarization System</h2>
            <p class="hero-subtitle">
                Developed by <strong>Om Singh Chouhan</strong> as a comprehensive MCA Deep Learning &amp; NLP project.
            </p>
        </div>
        """,
        unsafe_allow_html=True,
    )

    col_a, col_b = st.columns(2, gap="large")
    with col_a:
        st.markdown(
            """
            <div class="glass-card">
                <h3>📌 Project Abstract &amp; Objectives</h3>
                <p>
                    Information overload makes reading long articles, technical reports, and research papers
                    time-consuming. This system applies Transformer-based abstractive summarization to distill
                    essential facts and core arguments into coherent, human-readable summaries.
                </p>
                <ul>
                    <li>Deliver fluent <strong>abstractive</strong> summaries using DistilBART.</li>
                    <li>Support <strong>Short, Medium, and Long</strong> granularity levels.</li>
                    <li>Process long documents via <strong>overlapping chunking</strong> instead of silent truncation.</li>
                    <li>Provide instant <strong>PDF/TXT upload</strong>, metrics, and <strong>.TXT export</strong>.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )
    with col_b:
        st.markdown(
            """
            <div class="glass-card">
                <h3>⚙️ Deep Learning Architecture</h3>
                <p>
                    The backend runs <code>sshleifer/distilbart-cnn-12-6</code>, a knowledge-distilled
                    BART (Bidirectional and Auto-Regressive Transformers) model fine-tuned on the
                    CNN/DailyMail summarization benchmark.
                </p>
                <ul>
                    <li><strong>Encoder / Decoder:</strong> 12 encoder layers, 6 decoder layers.</li>
                    <li><strong>Context Window:</strong> 1,024 tokens per forward pass.</li>
                    <li><strong>Decoding Strategy:</strong> Beam Search (<code>num_beams=4</code>) with n-gram repetition penalty.</li>
                    <li><strong>Long-Document Strategy:</strong> Sentence-boundary overlapping chunks (850 tokens, 100-token overlap) + hierarchical Map-Reduce combine stage.</li>
                </ul>
            </div>
            """,
            unsafe_allow_html=True,
        )

    st.markdown("### 🏗️ System Architecture")
    render_svg(ARCH_PATH)


def main() -> None:
    """Application entrypoint."""
    load_custom_styles()
    selected_page = render_sidebar()

    if selected_page == "🏠 Home Dashboard":
        render_home_dashboard()
    elif selected_page == "✍️ Text Summarizer":
        render_text_summarizer()
    elif selected_page == "📄 Document Summarizer":
        render_document_summarizer()
    elif selected_page == "ℹ️ About Project":
        render_about_project()

    st.markdown(
        """
        <div class="footer-note">
            AI Text Summarization System • Powered by Hugging Face DistilBART &amp; PyTorch • Developed by Om Singh Chouhan
        </div>
        """,
        unsafe_allow_html=True,
    )


if __name__ == "__main__":
    main()
