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
@st.cache_resource
def load_model():
    return joblib.load("invoice_classifier_fast.pkl")

model = load_model()
# ══════════════════════════════════════════════════════════════════════════════
# INVOICEIQ — RESPONSIVE LIGHT / DARK MODE CSS
# ══════════════════════════════════════════════════════════════════════════════

st.markdown("""
<style>

/* ==========================================================================
   THEME VARIABLES
   ========================================================================== */

:root {
    /* Light mode */
    --iq-bg-primary: #f8fafc;
    --iq-bg-secondary: #eef2ff;
    --iq-bg-tertiary: #f5f3ff;

    --iq-text-primary: #172033;
    --iq-text-secondary: #475569;
    --iq-text-muted: #64748b;

    --iq-card-bg: rgba(255, 255, 255, 0.82);
    --iq-card-bg-solid: #ffffff;
    --iq-card-border: rgba(148, 163, 184, 0.30);

    --iq-input-bg: rgba(255, 255, 255, 0.90);
    --iq-input-border: rgba(100, 116, 139, 0.30);

    --iq-accent: #4f46e5;
    --iq-accent-hover: #4338ca;

    --iq-shadow: rgba(15, 23, 42, 0.10);
    --iq-shadow-strong: rgba(15, 23, 42, 0.16);
}


/* ==================================
   DARK MODE
   ================================================== */

[data-theme="dark"] {
    --iq-bg-primary: #080d19;
    --iq-bg-secondary: #0f172a;
    --iq-bg-tertiary: #17112b;

    --iq-text-primary: #f8fafc;
    --iq-text-secondary: #cbd5e1;
    --iq-text-muted: #94a3b8;

    --iq-card-bg: rgba(30, 41, 59, 0.78);
    --iq-card-bg-solid: #1e293b;
    --iq-card-border: rgba(148, 163, 184, 0.20);

    --iq-input-bg: rgba(15, 23, 42, 0.75);
    --iq-input-border: rgba(148, 163, 184, 0.25);

    --iq-accent: #818cf8;
    --iq-accent-hover: #a5b4fc;

    --iq-shadow: rgba(0, 0, 0, 0.30);
    --iq-shadow-strong: rgba(0, 0, 0, 0.45);
}


/* ========================================
   MAIN STREAMLIT APPLICATION
   ============================== */

.stApp {
    background:
        radial-gradient(
            circle at 8% 15%,
            rgba(96, 165, 250, 0.20),
            transparent 28%
        ),
        radial-gradient(
            circle at 92% 8%,
            rgba(168, 85, 247, 0.17),
            transparent 28%
        ),
        radial-gradient(
            circle at 85% 82%,
            rgba(45, 212, 191, 0.13),
            transparent 30%
        ),
        linear-gradient(
            135deg,
            var(--iq-bg-primary) 0%,
            var(--iq-bg-secondary) 52%,
            var(--iq-bg-tertiary) 100%
        );

    min-height: 100vh;
}


/* ================================
   MAIN CONTENT CONTAINER
   ===================================== */

.block-container {
    max-width: 1400px;
    padding-top: 2rem;
    padding-bottom: 3rem;
    padding-left: 2rem;
    padding-right: 2rem;
}


/* ==========================================================================
   GLOBAL TEXT
   ========================================================================== */

.stApp h1,
.stApp h2,
.stApp h3,
.stApp h4,
.stApp h5,
.stApp h6 {
    color: var(--iq-text-primary) !important;
}

.stApp p {
    color: var(--iq-text-secondary);
}

.stApp label {
    color: var(--iq-text-primary) !important;
}


/* ==============================
   INVOICEIQ TITLE
   ===================================== */

.stApp h1 {
    font-weight: 750 !important;
    letter-spacing: -0.5px;
}


/* ==============================
   CAPTIONS
   ======================================= */

[data-testid="stCaptionContainer"] {
    color: var(--iq-text-muted) !important;
}

[data-testid="stCaptionContainer"] p {
    color: var(--iq-text-muted) !important;
}


/* ===============================
   GLASS CONTAINERS
   ================================================= */

[data-testid="stVerticalBlockBorderWrapper"] {
    background: var(--iq-card-bg) !important;
    border: 1px solid var(--iq-card-border) !important;
    border-radius: 18px !important;

    box-shadow:
        0 8px 30px var(--iq-shadow) !important;

    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);
}


/* ==========================================================================
   CUSTOM GLASS CARD
   ========================================================================== */

.glass-card {
    background: var(--iq-card-bg) !important;

    border: 1px solid var(--iq-card-border);

    border-radius: 20px;

    padding: 25px;

    box-shadow:
        0 8px 32px var(--iq-shadow);

    backdrop-filter: blur(18px);
    -webkit-backdrop-filter: blur(18px);

    color: var(--iq-text-primary) !important;
}

.glass-card h1,
.glass-card h2,
.glass-card h3,
.glass-card h4 {
    color: var(--iq-text-primary) !important;
}

.glass-card p {
    color: var(--iq-text-secondary) !important;
}


/* ==========================================================================
   TABS
   ========================================================================== */

.stTabs [data-baseweb="tab-list"] {
    gap: 6px;
    background: transparent;
}

.stTabs [data-baseweb="tab"] {
    color: var(--iq-text-secondary) !important;
    font-weight: 600;
    border-radius: 10px 10px 0 0;
    padding: 10px 18px;
}

.stTabs [data-baseweb="tab"] p {
    color: inherit !important;
}

.stTabs [aria-selected="true"] {
    color: var(--iq-accent) !important;
}

.stTabs [aria-selected="true"] p {
    color: var(--iq-accent) !important;
}


/* ==========================================================================
   FILE UPLOADER
   ========================================================================== */

[data-testid="stFileUploader"] {
    background: var(--iq-card-bg);
    border-radius: 16px;
    padding: 4px;
}

[data-testid="stFileUploaderDropzone"] {
    background: var(--iq-input-bg) !important;

    border: 1px dashed var(--iq-input-border) !important;

    border-radius: 14px !important;

    min-height: 150px;
}

[data-testid="stFileUploaderDropzone"] * {
    color: var(--iq-text-secondary) !important;
}

[data-testid="stFileUploaderDropzone"] button {
    color: var(--iq-text-primary) !important;
    border-color: var(--iq-input-border) !important;
    background: var(--iq-card-bg-solid) !important;
}


/* ==========================================================================
   TEXT INPUTS / SELECTS / TEXT AREAS
   ========================================================================== */

[data-baseweb="input"],
[data-baseweb="textarea"],
[data-baseweb="select"] {
    background-color: var(--iq-input-bg) !important;
    color: var(--iq-text-primary) !important;
}

[data-baseweb="input"] input,
[data-baseweb="textarea"] textarea {
    color: var(--iq-text-primary) !important;
    background: transparent !important;
}

[data-baseweb="input"] input::placeholder,
[data-baseweb="textarea"] textarea::placeholder {
    color: var(--iq-text-muted) !important;
}


/* ==========================================================================
   SLIDERS
   ========================================================================== */

[data-testid="stSlider"] {
    color: var(--iq-text-primary);
}

[data-testid="stSlider"] label {
    color: var(--iq-text-primary) !important;
}


/* ==========================================================================
   BUTTONS
   ========================================================================== */

.stButton > button,
.stFormSubmitButton > button,
.stDownloadButton > button {
    border-radius: 10px !important;

    font-weight: 600 !important;

    transition:
        transform 0.15s ease,
        box-shadow 0.15s ease,
        background 0.15s ease;

    min-height: 42px;
}

.stButton > button:hover,
.stFormSubmitButton > button:hover,
.stDownloadButton > button:hover {
    transform: translateY(-1px);

    box-shadow:
        0 5px 15px var(--iq-shadow);
}


/* ==========================================================================
   PRIMARY BUTTONS
   ========================================================================== */

button[kind="primary"] {
    background:
        linear-gradient(
            135deg,
            var(--iq-accent),
            var(--iq-accent-hover)
        ) !important;

    color: #ffffff !important;

    border: none !important;

    box-shadow:
        0 5px 15px rgba(79, 70, 229, 0.25);
}

button[kind="primary"]:hover {
    color: #ffffff !important;
}


/* ==========================================================================
   METRICS
   ========================================================================== */

[data-testid="stMetric"] {
    background: var(--iq-card-bg);

    border: 1px solid var(--iq-card-border);

    border-radius: 15px;

    padding: 16px;

    box-shadow:
        0 5px 20px var(--iq-shadow);
}

[data-testid="stMetricLabel"] {
    color: var(--iq-text-secondary) !important;
}

[data-testid="stMetricLabel"] p {
    color: var(--iq-text-secondary) !important;
}

[data-testid="stMetricValue"] {
    color: var(--iq-text-primary) !important;
}

[data-testid="stMetricDelta"] {
    color: var(--iq-text-secondary) !important;
}


/* ==========================================================================
   EXPANDERS
   ========================================================================== */

[data-testid="stExpander"] {
    background: var(--iq-card-bg) !important;

    border: 1px solid var(--iq-card-border) !important;

    border-radius: 14px !important;

    overflow: hidden;
}

[data-testid="stExpander"] summary {
    color: var(--iq-text-primary) !important;
}

[data-testid="stExpander"] summary p {
    color: var(--iq-text-primary) !important;
}


/* ==========================================================================
   INFO / SUCCESS / WARNING / ERROR
   ========================================================================== */

[data-testid="stAlert"] {
    border-radius: 12px !important;
}


/* ==========================================================================
   TABLES
   ========================================================================== */

[data-testid="stTable"] {
    background: var(--iq-card-bg) !important;

    border-radius: 12px;

    overflow: hidden;
}

[data-testid="stDataFrame"] {
    border-radius: 12px;
    overflow: hidden;
}


/* ==========================================================================
   PROGRESS / STATUS
   ========================================================================== */

[data-testid="stStatusWidget"] {
    background: var(--iq-card-bg) !important;

    border: 1px solid var(--iq-card-border);

    border-radius: 14px;
}


/* ==========================================================================
   SIDEBAR
   ========================================================================== */

[data-testid="stSidebar"] {
    background:
        linear-gradient(
            180deg,
            var(--iq-bg-primary),
            var(--iq-bg-secondary)
        ) !important;

    border-right: 1px solid var(--iq-card-border);
}

[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] h4 {
    color: var(--iq-text-primary) !important;
}

[data-testid="stSidebar"] p,
[data-testid="stSidebar"] label {
    color: var(--iq-text-secondary) !important;
}


/* ==========================================================================
   CHECKBOX / RADIO
   ========================================================================== */

[data-testid="stCheckbox"] label,
[data-testid="stRadio"] label {
    color: var(--iq-text-primary) !important;
}


/* ==========================================================================
   BADGES
   ========================================================================== */

[data-testid="stBadge"] {
    font-weight: 700;
}


/* ==========================================================================
   ICON VISIBILITY
   ========================================================================== */

/*
   Prevent Material icons from becoming invisible when the application
   switches between Light and Dark mode.
*/

.material-icons,
.material-symbols-rounded,
[class*="material-symbols"],
[class*="material-icons"] {
    opacity: 1 !important;
}


/* ==========================================================================
   DOWNLOAD BUTTON ICONS
   ========================================================================== */

.stDownloadButton svg,
.stButton svg,
.stFormSubmitButton svg {
    opacity: 1 !important;
}


/* ==========================================================================
   LINKS
   ========================================================================== */

.stApp a {
    color: var(--iq-accent) !important;
}

.stApp a:hover {
    color: var(--iq-accent-hover) !important;
}


/* ==========================================================================
   SCROLLBAR
   ========================================================================== */

::-webkit-scrollbar {
    width: 8px;
    height: 8px;
}

::-webkit-scrollbar-track {
    background: transparent;
}

::-webkit-scrollbar-thumb {
    background: rgba(100, 116, 139, 0.35);
    border-radius: 10px;
}

::-webkit-scrollbar-thumb:hover {
    background: rgba(100, 116, 139, 0.55);
}


/* ==========================================================================
   MOBILE RESPONSIVENESS
   ========================================================================== */

@media (max-width: 768px) {

    .block-container {
        padding-left: 1rem;
        padding-right: 1rem;
        padding-top: 1rem;
        padding-bottom: 2rem;
    }

    .stApp h1 {
        font-size: 30px !important;
    }

    .stApp h2 {
        font-size: 24px !important;
    }

    .stApp h3 {
        font-size: 20px !important;
    }

    .glass-card {
        padding: 18px;
        border-radius: 15px;
    }

    [data-testid="stFileUploaderDropzone"] {
        min-height: 125px;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 8px 10px;
        font-size: 14px;
    }
}


/* ==========================================================================
   VERY SMALL SCREENS
   ========================================================================== */

@media (max-width: 480px) {

    .block-container {
        padding-left: 0.75rem;
        padding-right: 0.75rem;
    }

    .stApp h1 {
        font-size: 26px !important;
    }

    .stApp h2 {
        font-size: 21px !important;
    }

    .stApp h3 {
        font-size: 18px !important;
    }

    [data-testid="stMetric"] {
        padding: 12px;
    }

    .stTabs [data-baseweb="tab"] {
        padding: 7px 8px;
        font-size: 13px;
    }
}

</style>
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
