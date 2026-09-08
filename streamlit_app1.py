import streamlit as st
import pdfplumber
import tempfile
import os
import re
import numpy as np
import pandas as pd
import joblib
from sklearn.feature_extraction.text import TfidfVectorizer

# ══════════════════════════════════════════════════════════════════════════════
# PAGE CONFIGURATION
# Must be the very first Streamlit call.
# ══════════════════════════════════════════════════════════════════════════════
# CSS 
# ══════════════════════════════════════════════════════════════════════════════
st.set_page_config(
    page_title="InvoiceIQ",
    page_icon=":material/description:",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom CSS
st.markdown("""
<style>

    /* Main application background */
    .stApp {
        background:
            radial-gradient(circle at 10% 20%, rgba(120, 180, 255, 0.25), transparent 30%),
            radial-gradient(circle at 90% 10%, rgba(200, 120, 255, 0.20), transparent 30%),
            radial-gradient(circle at 80% 80%, rgba(80, 220, 180, 0.18), transparent 30%),
            linear-gradient(135deg, #f8fafc 0%, #eef2ff 50%, #f5f3ff 100%);
        min-height: 100vh;
    }

    /* Make the main content slightly transparent */
    .block-container {
        padding-top: 2rem;
        padding-bottom: 3rem;
    }

    /* Glassmorphism card */
    .glass-card {
        background: rgba(255, 255, 255, 0.55);
        backdrop-filter: blur(15px);
        -webkit-backdrop-filter: blur(15px);
        border: 1px solid rgba(255, 255, 255, 0.5);
        border-radius: 20px;
        padding: 25px;
        box-shadow: 0 8px 32px rgba(31, 38, 135, 0.10);
    }

    /* Title */
    .app-title {
        font-size: 42px;
        font-weight: 700;
        color: #1e293b;
        text-align: center;
        margin-bottom: 10px;
    }

    .app-subtitle {
        text-align: center;
        color: #64748b;
        font-size: 18px;
        margin-bottom: 30px;
    }

</style>
""", unsafe_allow_html=True)


# Your application
st.markdown(
    '<div class="app-title">✨ My Web Application</div>',
    unsafe_allow_html=True
)

st.markdown(
    '<div class="app-subtitle">A beautiful Streamlit interface</div>',
    unsafe_allow_html=True
)

# Example card
st.markdown("""
<div class="glass-card">
    <h2>Welcome 👋</h2>
    <p>
        This is a glassmorphism-style container sitting on top
        of a soft gradient background.
    </p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════════════════════════


st.title("InvoiceIQ")
st.caption("PDF summarization and document classification using TF-IDF & Machine Learning.")

MODEL_PATH = "invoice_classifier_fast.pkl"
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
    st.caption("App v2.0.0 · InvoiceIQ - text PDF only")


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
    st.header("PDF summarization")
    with st.form("summarization_form"):
        uploaded_files = st.file_uploader("Upload PDF files", type="pdf", accept_multiple_files=True)
        submitted = st.form_submit_button("Summarize", type="primary")

    if submitted and uploaded_files:
        for uploaded_file in uploaded_files:
            with st.container(border=True):
                st.subheader(f":material/picture_as_pdf: {uploaded_file.name}")
                temp_path = save_uploaded_file(uploaded_file)
                try:
                    with st.status(f"Processing {uploaded_file.name}..."):
                        text, low_text = get_text(temp_path) # REMOVED dpi
                        if low_text:
                            st.warning("Very little text found. OCR is disabled on cloud. Use text-based PDFs.")
                        summary = summarize_with_tfidf(text, top_n=top_n, max_words=max_words)
                    
                    st.metric("Word count", f"{get_word_count(text):,}")
                    st.subheader("Summary")
                    st.info(summary)
                    st.download_button("Download summary", data=summary, file_name=f"summary_{uploaded_file.name}.txt")
                    with st.expander("View full extracted text"): st.write(text)
                finally:
                    os.remove(temp_path)
# ══════════════════════════════════════════════════════════════════════════════
# TAB2 — PDF CLASSIFICATION

# ══════════════════════════════════════════════════════════════════════════════
@st.fragment
def classification_tab():
    st.header("Document classification")
    with st.form("classification_form"):
        uploaded_invoice = st.file_uploader("Upload PDF", type=["pdf"])
        submitted = st.form_submit_button("Classify document", type="primary")

    if submitted and uploaded_invoice:
        temp_path = save_uploaded_file(uploaded_invoice)
        try:
            with st.status("Analysing document..."):
                text, low_text = get_text(temp_path) # REMOVED dpi
                pred_class = model.predict([text])[0]
                
                invoice_classes = ["7000_invoices", "jakub_generated"]
                final_label = "INVOICE" if pred_class in invoice_classes else "NOT AN INVOICE"
                badge_color = "green" if final_label == "INVOICE" else "red"

            st.badge(final_label, color=badge_color)
            st.caption(f"Model detected: {pred_class}")
            st.metric("Word count", f"{get_word_count(text):,}")
            
            if hasattr(model.named_steps['clf'], 'predict_proba'):
                probas = model.predict_proba([text])[0]
                prob_df = pd.DataFrame({"Class": model.classes_, "Confidence": probas})
                st.bar_chart(prob_df.set_index("Class")["Confidence"])

            tfidf_data = get_tfidf_top_terms(text)
            if tfidf_data:
                st.table(pd.DataFrame(tfidf_data, columns=["Term", "TF-IDF score"]).round(4))
            with st.expander("View full extracted text"): st.write(text)
        finally:
            os.remove(temp_path)


# ══════════════════════════════════════════════════════════════════════════════
# RUN TABS
# Each tab function is decorated with @st.fragment so they rerun
# independently — interacting with Tab 1 won't trigger Tab 2 to rerun.
# ══════════════════════════════════════════════════════════════════════════════
with tab1:
    summarization_tab()

with tab2:
    classification_tab()
