import streamlit as st
import pdfplumber
import tempfile
import os
import re
import json
import numpy as np
from PIL import Image
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer
from pdf2image import convert_from_path
import pytesseract

# Optional on Windows: uncomment and set your Tesseract path
# pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# Must be the very first Streamlit call.
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="InvoiceIQ",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="collapsed"
)

st.title("InvoiceIQ")
st.caption("PDF summarization and document classification using TF-IDF & Machine Learning.")

MODEL_PATH = r"C:\Users\User1\invoice_classifier_fast.pkl"
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(f"Model file '{MODEL_PATH}' not found.")
        st.stop()
    return joblib.load(MODEL_PATH)
# ══════════════════════════════════════════════════════════════════════════════
# LOAD ML MODEL
# st.cache_resource is the correct decorator for ML models —
# loads once globally, reused across all users and sessions.
# Acts as a singleton — no copy is made, saving memory.
# ══════════════════════════════════════════════════════════════════════════════
@st.cache_resource
def load_model():
    if not os.path.exists(MODEL_PATH):
        st.error(
            f"Model file '{MODEL_PATH}' not found. "
            "Place it in the same folder as this script."
        )
        st.stop()
    return joblib.load(MODEL_PATH)

model = load_model()

# Lightweight confirmation — st.caption instead of st.success
# so it doesn't clutter the top of the app
st.caption(":material/check_circle: ML model loaded successfully.")


# ══════════════════════════════════════════════════════════════════════════════
# SIDEBAR — Global settings only
# ══════════════════════════════════════════════════════════════════════════════
with st.sidebar:
    st.header("Settings")

    st.subheader("Summarization")
    top_n = st.slider(
        "Number of key sentences",
        min_value=1, max_value=5, value=2,
        help="How many top-scoring sentences to include in the summary."
    )
    max_words = st.slider(
        "Max summary words",
        min_value=30, max_value=150, value=60,
        help="Truncate the summary to this many words."
    )

    st.subheader("OCR quality")
    ocr_dpi = st.selectbox(
        "DPI for scanned PDFs",
        options=[150, 200, 300],
        index=2,
        help="Higher DPI = better OCR accuracy but slower processing."
    )

    st.caption("App v2.0.0 · InvoiceIQ")


# ══════════════════════════════════════════════════════════════════════════════
# HELPER FUNCTIONS
# ══════════════════════════════════════════════════════════════════════════════

def save_uploaded_file(uploaded_file):
    """
    Saves a Streamlit UploadedFile to a temp file on disk.
    pdfplumber and pdf2image need a real file path, not a buffer.
    Always clean up the temp file in a finally block after use.
    """
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as temp:
        temp.write(uploaded_file.getvalue())
        return temp.name


def extract_text_from_pdf(file_path):
    """
    Extracts text from a PDF using pdfplumber.
    Fast and accurate for text-based PDFs.
    """
    text = []
    try:
        with pdfplumber.open(file_path) as pdf:
            for page in pdf.pages:
                page_text = page.extract_text()
                if page_text:
                    text.append(page_text)
    except Exception as e:
        raise RuntimeError(f"pdfplumber failed: {e}")
    return " ".join(text)


def ocr_text_from_pdf(file_path, dpi=300):
    """
    OCR fallback for scanned/image-based PDFs.
    DPI is configurable from the sidebar.
    """
    text = []
    try:
        images = convert_from_path(file_path, dpi=dpi)
        for i, img in enumerate(images, start=1):
            page_text = pytesseract.image_to_string(img)
            if page_text.strip():
                text.append(f"--- Page {i} ---\n{page_text}")
    except Exception as e:
        raise RuntimeError(f"OCR failed: {e}")
    return " ".join(text)


def get_text(file_path, dpi=300):
    """
    Tries normal extraction first; falls back to OCR if text is too short.
    Returns (text, ocr_used) so the UI can show which method was used.
    """
    text = extract_text_from_pdf(file_path)
    if len(text.strip()) < 20:
        text = ocr_text_from_pdf(file_path, dpi=dpi)
        return text, True
    return text, False


def get_word_count(text):
    """Counts words using regex word boundaries for accuracy."""
    return len(re.findall(r'\b\w+\b', text))


def summarize_with_tfidf(text, top_n=2, max_words=60):
    """
    Concise TF-IDF summarization:
    1. Splits text into sentences.
    2. Scores each sentence by total TF-IDF weight.
    3. Returns top_n highest-scoring sentences truncated to max_words.
    """
    if not text or not text.strip():
        return "No text found."

    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

    if not sentences:
        return "No meaningful sentences found."

    if len(sentences) <= top_n:
        summary = " ".join(sentences)
    else:
        vectorizer = TfidfVectorizer(stop_words="english")
        try:
            tfidf_matrix = vectorizer.fit_transform(sentences)
        except ValueError:
            return " ".join(sentences[:top_n])

        sentence_scores = np.asarray(tfidf_matrix.sum(axis=1)).ravel()
        top_indices = sorted(sentence_scores.argsort()[-top_n:])
        summary = " ".join(sentences[i] for i in top_indices)

    words = summary.split()
    if len(words) > max_words:
        summary = " ".join(words[:max_words]) + "..."

    return summary


def get_tfidf_top_terms(text, max_features=10):
    """
    Computes TF-IDF scores for the document and returns
    the top max_features terms sorted by mean score.
    Returns a list of (term, score) tuples.
    """
    sentences = re.split(r'(?<=[.!?])\s+', text.strip())
    sentences = [s.strip() for s in sentences if len(s.strip()) > 15]

    if len(sentences) < 2:
        return []

    vectorizer = TfidfVectorizer(stop_words="english", max_features=max_features)
    try:
        tfidf_matrix = vectorizer.fit_transform(sentences)
        feature_names = vectorizer.get_feature_names_out()
        mean_scores = np.asarray(tfidf_matrix.mean(axis=0)).ravel()
        return sorted(
            zip(feature_names, mean_scores),
            key=lambda x: x[1],
            reverse=True
        )
    except ValueError:
        return []


# ══════════════════════════════════════════════════════════════════════════════
# TABS
# ══════════════════════════════════════════════════════════════════════════════
tab1, tab2 = st.tabs([
    "PDF Summarization",
    "Classify Document"
])


# ══════════════════════════════════════════════════════════════════════════════
# TAB 1 — PDF SUMMARIZATION
# @st.fragment makes this tab rerun independently from Tab 2.
# ══════════════════════════════════════════════════════════════════════════════
@st.fragment
def summarization_tab():
    st.header("PDF summarization", anchor=False)
    st.caption(
        "Upload one or more PDFs"
    )

    # st.form batches file upload + submit into a single rerun
    with st.form("summarization_form", border=False):
        uploaded_files = st.file_uploader(
            "Upload PDF files",
            type="pdf",
            accept_multiple_files=True,
            key="pdf_uploader"
        )
        submitted = st.form_submit_button(
            "Summarize",
            icon=":material/summarize:",
            type="primary"
        )

    if submitted and uploaded_files:
        for uploaded_file in uploaded_files:

            # Bordered container groups all results for one file visually
            with st.container(border=True):
                st.subheader(
                    f":material/picture_as_pdf: {uploaded_file.name}",
                    anchor=False
                )
                temp_path = None

                try:
                    temp_path = save_uploaded_file(uploaded_file)

                    # st.status shows each processing step clearly
                    with st.status(
                        f"Processing {uploaded_file.name}...",
                        expanded=True
                    ) as status:
                        st.write("Extracting text...")
                        text, ocr_used = get_text(temp_path, dpi=ocr_dpi)

                        if ocr_used:
                            st.write("Normal extraction found no text — OCR used.")
                        else:
                            st.write("Text extracted successfully.")

                        if not text.strip():
                            status.update(
                                label="Extraction failed.",
                                state="error",
                                expanded=False
                            )
                            st.warning(
                                f"No text could be extracted from "
                                f"**{uploaded_file.name}**."
                            )
                        else:
                            st.write("Generating summary...")
                            summary = summarize_with_tfidf(
                                text,
                                top_n=top_n,
                                max_words=max_words
                            )
                            status.update(
                                label="Done!",
                                state="complete",
                                expanded=False
                            )

                    if text.strip():
                        # ── Metrics row ───────────────────────────────────
                        col1, col2, col3 = st.columns(3)
                        with col1:
                            st.metric("Word count", f"{get_word_count(text):,}")
                        with col2:
                            st.metric("Character count", f"{len(text):,}")
                        with col3:
                            st.metric(
                                "Extraction method",
                                "OCR" if ocr_used else "Normal"
                            )

                        # ── Summary ───────────────────────────────────────
                        st.subheader("Summary", anchor=False)
                        st.info(summary, icon=":material/summarize:")

                        # ── Download button ───────────────────────────────
                        with st.container(horizontal=True):
                            st.download_button(
                                label="Download summary",
                                icon=":material/download:",
                                data=summary,
                                file_name=f"summary_{uploaded_file.name}.txt",
                                mime="text/plain",
                                key=f"download_{uploaded_file.name}"
                            )

                        # ── Full text in expander ─────────────────────────
                        with st.expander(
                            "View full extracted text",
                            icon=":material/article:"
                        ):
                            st.write(text)

                        st.toast(
                            f"Summary ready for {uploaded_file.name}!",
                            icon=":material/check_circle:"
                        )

                except Exception as e:
                    st.error(
                        f"Error processing **{uploaded_file.name}**: {str(e)}"
                    )

                finally:
                    if temp_path and os.path.exists(temp_path):
                        os.remove(temp_path)

    elif submitted and not uploaded_files:
        st.warning("Please upload at least one PDF file first.")
    else:
        st.caption(
            "Upload one or more PDF files and click **Summarize** to begin."
        )


# ══════════════════════════════════════════════════════════════════════════════
# TAB 2 — CLASSIFY DOCUMENT (ML MODEL)
# Uses joblib ML model entirely — no keyword matching.
# Shows: predicted label, class probabilities table + chart,
# TF-IDF top terms table + chart.
# @st.fragment makes this tab rerun independently from Tab 1.
# ══════════════════════════════════════════════════════════════════════════════

@st.fragment
def classification_tab():
    st.header("Document classification", anchor=False)
    st.caption("Upload a PDF. The ML model predicts whether it is an Invoice or Not!")

    with st.form("classification_form", border=False):
        uploaded_invoice = st.file_uploader("Upload PDF", type=["pdf"], key="invoice_uploader")
        submitted = st.form_submit_button("Classify document", icon=":material/search:", type="primary")

    if submitted and uploaded_invoice:
        temp_path = None
        try:
            temp_path = save_uploaded_file(uploaded_invoice)

            with st.status("Analysing document...", expanded=True) as status:
                st.write("Extracting text...")
                text, ocr_used = get_text(temp_path, dpi=ocr_dpi)

                if not text.strip():
                    status.update(label="Extraction failed.", state="error", expanded=False)
                    st.warning("No text could be extracted.")
                    return

                # 2. ML Model prediction
                st.write("Running ML model...")
                pred_class = model.predict([text])[0]

                # MAP 4 classes to Invoice Y/N
                invoice_classes = ["7000_invoices", "jakub_generated"]
                if pred_class in invoice_classes:
                    final_label = "INVOICE"
                    badge_color = "green"
                    badge_icon = ":material/check_circle:"
                else:
                    final_label = "NOT AN INVOICE"
                    badge_color = "red"
                    badge_icon = ":material/cancel:"

                # Get confidence scores for all 4 classes
                if hasattr(model.named_steps['clf'], 'decision_function'):
                    scores = model.decision_function([text])[0]
                    exp_scores = np.exp(scores - np.max(scores))
                    probas = exp_scores / exp_scores.sum()
                else:
                    probas = None

                status.update(label="Classification complete!", state="complete", expanded=False)

            # 3. Display Result
            with st.container(border=True):
                st.subheader("Classification result", anchor=False)
                st.badge(final_label, icon=badge_icon, color=badge_color)
                st.caption(f"Model detected: {pred_class}")

                col1, col2, col3 = st.columns(3)
                with col1: st.metric("Word count", f"{get_word_count(text):,}")
                with col2: st.metric("Character count", f"{len(text):,}")
                with col3: st.metric("Extraction method", "OCR" if ocr_used else "Normal")

            # 4. Show 4-class confidence scores
            if probas is not None:
                st.subheader("Model confidence for each class", anchor=False)
                prob_df = pd.DataFrame({"Class": model.classes_, "Confidence": probas})
                prob_df = prob_df.sort_values("Confidence", ascending=False)
                st.bar_chart(prob_df.set_index("Class")["Confidence"])

            # 5. TF-IDF top terms
            st.subheader("TF-IDF top terms", anchor=False)
            tfidf_data = get_tfidf_top_terms(text, max_features=10)
            if tfidf_data:
                tfidf_df = pd.DataFrame(tfidf_data, columns=["Term", "TF-IDF score"])
                tfidf_df["TF-IDF score"] = tfidf_df["TF-IDF score"].round(4)
                st.table(tfidf_df)

            with st.expander("View full extracted text", icon=":material/article:"):
                st.write(text)

            st.toast("Document classified!", icon=":material/check_circle:")

        except Exception as e:
            st.error(f"An error occurred: {str(e)}")
        finally:
            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

    elif submitted and not uploaded_invoice:
        st.warning("Please upload a PDF file first.")
    else:
        st.caption("Upload a PDF file and click **Classify document** to begin.")

# ══════════════════════════════════════════════════════════════════════════════
# RUN TABS
# Each tab function is decorated with @st.fragment so they rerun
# independently — interacting with Tab 1 won't trigger Tab 2 to rerun.
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    summarization_tab()

with tab2:
    classification_tab()