import streamlit as st
import nltk
import re
import math
import io
from collections import Counter

# PDF extraction
try:
    import pdfplumber
    PDF_SUPPORT = True
except ImportError:
    PDF_SUPPORT = False

# Download NLTK data
@st.cache_resource
def download_nltk():
    nltk.download('punkt', quiet=True)
    nltk.download('stopwords', quiet=True)
    nltk.download('punkt_tab', quiet=True)
    nltk.download('averaged_perceptron_tagger', quiet=True)
    nltk.download('wordnet', quiet=True)

download_nltk()

from nltk.tokenize import sent_tokenize, word_tokenize
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer

# ─── PAGE CONFIG ─────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="DocQuery",
    page_icon="D",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# ─── CSS ─────────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=DM+Serif+Display:ital@0;1&family=DM+Mono:wght@400;500&family=DM+Sans:wght@300;400;500;600&display=swap');

:root {
    --bg:       #111009;
    --surface:  #181510;
    --panel:    #1e1a11;
    --border:   #2e2818;
    --border2:  #3d3420;
    --amber:    #e8a020;
    --amber2:   #f5c842;
    --rust:     #c45c2a;
    --cream:    #e8dcc8;
    --muted:    #6b5f44;
    --dim:      #4a4030;
    --green:    #7ab87a;
    --red:      #c45c5c;
    --serif:    'DM Serif Display', Georgia, serif;
    --mono:     'DM Mono', 'Courier New', monospace;
    --sans:     'DM Sans', sans-serif;
}

html, body, [class*="css"] {
    font-family: var(--sans) !important;
    background-color: var(--bg) !important;
    color: var(--cream) !important;
}

.stApp { background-color: var(--bg) !important; }

.block-container {
    padding: 0 !important;
    max-width: 100% !important;
}

#MainMenu, footer, header { visibility: hidden; }
[data-testid="stToolbar"] { display: none; }
.stDeployButton { display: none; }

/* ── MASTHEAD ── */
.dq-masthead {
    background: var(--surface);
    border-bottom: 1px solid var(--border2);
    padding: 24px 48px 20px 48px;
    position: relative;
    overflow: hidden;
}
.dq-masthead::after {
    content: '';
    position: absolute;
    bottom: 0; left: 48px; right: 48px;
    height: 1px;
    background: linear-gradient(90deg, transparent, var(--amber), transparent);
    opacity: 0.5;
}
.dq-rule {
    height: 3px;
    background: var(--amber);
    width: 48px;
    margin-bottom: 12px;
}
.dq-title {
    font-family: var(--serif) !important;
    font-size: 42px;
    color: var(--cream) !important;
    line-height: 1;
    letter-spacing: -0.5px;
    margin: 0;
}
.dq-title em {
    font-style: italic;
    color: var(--amber);
}
.dq-sub {
    font-family: var(--mono) !important;
    font-size: 10px;
    color: var(--muted);
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 8px;
}
.dq-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    font-family: var(--mono) !important;
    font-size: 10px;
    color: var(--amber);
    letter-spacing: 2px;
    text-transform: uppercase;
    border: 1px solid var(--border2);
    padding: 4px 12px;
    background: var(--panel);
}
.dq-dot {
    width: 6px; height: 6px;
    border-radius: 50%;
    background: var(--green);
    animation: glow 2s ease-in-out infinite;
}
@keyframes glow {
    0%, 100% { box-shadow: 0 0 0 0 rgba(122,184,122,0.5); }
    50%       { box-shadow: 0 0 0 4px rgba(122,184,122,0); }
}

/* ── SECTION HEADERS ── */
.dq-section {
    font-family: var(--mono) !important;
    font-size: 9px;
    letter-spacing: 4px;
    text-transform: uppercase;
    color: var(--muted);
    margin-bottom: 12px;
    padding-bottom: 8px;
    border-bottom: 1px solid var(--border);
    display: flex;
    align-items: center;
    justify-content: space-between;
}
.dq-section-num {
    color: var(--amber);
    opacity: 0.6;
}

/* ── PANELS ── */
.dq-panel {
    background: var(--panel);
    border: 1px solid var(--border);
    padding: 24px;
    margin-bottom: 16px;
    position: relative;
}
.dq-panel-accent {
    background: var(--panel);
    border: 1px solid var(--border2);
    border-left: 3px solid var(--amber);
    padding: 20px 24px;
    margin-bottom: 16px;
}

/* ── ANSWER DISPLAY ── */
.dq-answer-wrap {
    background: var(--surface);
    border: 1px solid var(--border2);
    padding: 28px;
    margin-bottom: 16px;
    position: relative;
}
.dq-answer-wrap::before {
    content: 'ANSWER';
    position: absolute;
    top: -1px; left: 20px;
    background: var(--amber);
    color: var(--bg);
    font-family: var(--mono) !important;
    font-size: 9px;
    letter-spacing: 3px;
    padding: 2px 10px;
    font-weight: 500;
}
.dq-answer-text {
    font-family: var(--serif) !important;
    font-size: 20px;
    color: var(--cream) !important;
    line-height: 1.6;
    margin: 12px 0 0 0;
}
.dq-answer-text mark {
    background: rgba(232,160,32,0.2);
    color: var(--amber2);
    padding: 0 2px;
    border-radius: 2px;
}
.dq-confidence {
    margin-top: 16px;
    display: flex;
    align-items: center;
    gap: 12px;
}
.dq-conf-label {
    font-family: var(--mono) !important;
    font-size: 10px;
    color: var(--muted);
    letter-spacing: 2px;
    text-transform: uppercase;
    white-space: nowrap;
}
.dq-conf-track {
    flex: 1;
    height: 3px;
    background: var(--border2);
    border-radius: 2px;
    overflow: hidden;
}
.dq-conf-fill {
    height: 100%;
    background: linear-gradient(90deg, var(--amber), var(--amber2));
    border-radius: 2px;
    transition: width 0.6s ease;
}
.dq-conf-val {
    font-family: var(--mono) !important;
    font-size: 12px;
    color: var(--amber);
    font-weight: 500;
    white-space: nowrap;
}

/* ── SOURCE SENTENCE ── */
.dq-source {
    background: rgba(232,160,32,0.04);
    border: 1px solid var(--border);
    border-left: 2px solid var(--amber);
    padding: 14px 18px;
    margin-bottom: 16px;
}
.dq-source-label {
    font-family: var(--mono) !important;
    font-size: 9px;
    letter-spacing: 3px;
    color: var(--muted);
    text-transform: uppercase;
    margin-bottom: 8px;
}
.dq-source-text {
    font-family: var(--sans) !important;
    font-size: 13px;
    color: var(--cream);
    line-height: 1.7;
    opacity: 0.8;
}

/* ── RANKED RESULTS ── */
.dq-rank-item {
    display: flex;
    gap: 16px;
    padding: 14px 0;
    border-bottom: 1px solid var(--border);
    align-items: flex-start;
}
.dq-rank-item:last-child { border-bottom: none; }
.dq-rank-num {
    font-family: var(--mono) !important;
    font-size: 11px;
    color: var(--amber);
    opacity: 0.5;
    min-width: 24px;
    margin-top: 2px;
}
.dq-rank-text {
    font-family: var(--sans) !important;
    font-size: 13px;
    color: var(--cream);
    line-height: 1.6;
    opacity: 0.75;
    flex: 1;
}
.dq-rank-score {
    font-family: var(--mono) !important;
    font-size: 10px;
    color: var(--muted);
    white-space: nowrap;
}

/* ── DOCUMENT STATS ── */
.dq-stats-row {
    display: flex;
    gap: 1px;
    margin-bottom: 16px;
    background: var(--border);
}
.dq-stat {
    flex: 1;
    background: var(--panel);
    padding: 16px 12px;
    text-align: center;
}
.dq-stat-val {
    font-family: var(--serif) !important;
    font-size: 28px;
    color: var(--amber);
    line-height: 1;
}
.dq-stat-key {
    font-family: var(--mono) !important;
    font-size: 9px;
    letter-spacing: 2px;
    color: var(--muted);
    text-transform: uppercase;
    margin-top: 4px;
}

/* ── HISTORY ── */
.dq-hist {
    border: 1px solid var(--border);
    padding: 12px 16px;
    margin-bottom: 8px;
    background: var(--surface);
    cursor: pointer;
    transition: border-color 0.15s;
}
.dq-hist:hover { border-color: var(--border2); }
.dq-hist-q {
    font-family: var(--sans) !important;
    font-size: 12px;
    color: var(--cream);
    margin-bottom: 4px;
    opacity: 0.8;
}
.dq-hist-a {
    font-family: var(--mono) !important;
    font-size: 11px;
    color: var(--amber);
    opacity: 0.7;
    white-space: nowrap;
    overflow: hidden;
    text-overflow: ellipsis;
}
.dq-hist-meta {
    font-family: var(--mono) !important;
    font-size: 9px;
    color: var(--muted);
    margin-top: 4px;
    letter-spacing: 1px;
}

/* ── KEYWORD PILLS ── */
.dq-kw {
    display: inline-block;
    background: rgba(232,160,32,0.08);
    border: 1px solid var(--border2);
    color: var(--amber);
    font-family: var(--mono) !important;
    font-size: 10px;
    padding: 3px 10px;
    margin: 3px;
    letter-spacing: 1px;
}

/* ── IDLE STATE ── */
.dq-idle {
    min-height: 260px;
    display: flex;
    flex-direction: column;
    align-items: center;
    justify-content: center;
    text-align: center;
    border: 1px solid var(--border);
    background: var(--panel);
    padding: 40px;
}
.dq-idle-title {
    font-family: var(--serif) !important;
    font-size: 36px;
    color: var(--border2) !important;
    font-style: italic;
}
.dq-idle-sub {
    font-family: var(--mono) !important;
    font-size: 10px;
    color: var(--dim);
    letter-spacing: 3px;
    text-transform: uppercase;
    margin-top: 10px;
}

/* ── STREAMLIT OVERRIDES ── */
.stTextArea textarea {
    background: var(--surface) !important;
    color: var(--cream) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 0 !important;
    font-family: var(--sans) !important;
    font-size: 13px !important;
    line-height: 1.7 !important;
}
.stTextArea textarea:focus {
    border-color: var(--amber) !important;
    box-shadow: 0 0 0 1px rgba(232,160,32,0.3) !important;
}
.stTextInput input {
    background: var(--surface) !important;
    color: var(--cream) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 0 !important;
    font-family: var(--sans) !important;
    font-size: 15px !important;
}
.stTextInput input:focus {
    border-color: var(--amber) !important;
    box-shadow: 0 0 0 1px rgba(232,160,32,0.3) !important;
}
.stButton > button {
    background: var(--amber) !important;
    color: var(--bg) !important;
    border: none !important;
    border-radius: 0 !important;
    font-family: var(--mono) !important;
    font-size: 11px !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
    font-weight: 500 !important;
    padding: 12px 28px !important;
    transition: all 0.2s !important;
}
.stButton > button:hover {
    background: var(--amber2) !important;
    transform: translateY(-1px) !important;
}
.stFileUploader {
    background: var(--panel) !important;
    border: 1px dashed var(--border2) !important;
    border-radius: 0 !important;
}
.stFileUploader label { color: var(--muted) !important; }
div[data-testid="column"] { padding: 6px !important; }
.stSlider [data-testid="stThumb"] { background: var(--amber) !important; }
.stRadio label { color: var(--cream) !important; font-family: var(--sans) !important; }
.stCheckbox label { color: var(--cream) !important; }
.stSelectbox > div > div {
    background: var(--surface) !important;
    border: 1px solid var(--border2) !important;
    border-radius: 0 !important;
    color: var(--cream) !important;
    font-family: var(--sans) !important;
}
.stTabs [data-baseweb="tab"] {
    background: var(--panel) !important;
    color: var(--muted) !important;
    border: 1px solid var(--border) !important;
    border-radius: 0 !important;
    font-family: var(--mono) !important;
    font-size: 10px !important;
    letter-spacing: 2px !important;
    text-transform: uppercase !important;
}
.stTabs [aria-selected="true"] {
    background: var(--amber) !important;
    color: var(--bg) !important;
    border-color: var(--amber) !important;
}
.stTabs [data-baseweb="tab-panel"] { padding: 0 !important; }
</style>
""", unsafe_allow_html=True)


# ─── NLP ENGINE ──────────────────────────────────────────────────────────────
class QAEngine:
    def __init__(self):
        self.lemmatizer = WordNetLemmatizer()
        self.stop_words = set(stopwords.words('english'))

    def preprocess(self, text):
        tokens = word_tokenize(text.lower())
        tokens = [
            self.lemmatizer.lemmatize(t)
            for t in tokens
            if t.isalnum() and t not in self.stop_words
        ]
        return tokens

    def tfidf_score(self, query_tokens, sentence_tokens, doc_token_freq, num_sentences):
        if not sentence_tokens:
            return 0.0
        score = 0.0
        for token in set(query_tokens):
            tf = sentence_tokens.count(token) / len(sentence_tokens)
            df = doc_token_freq.get(token, 0)
            idf = math.log((num_sentences + 1) / (df + 1)) + 1
            score += tf * idf
        return score

    def extract_answer_span(self, question, sentence):
        q_lower = question.lower()
        s_lower = sentence.lower()
        words   = sentence.split()

        # Question type detection
        if re.search(r'\bwho\b', q_lower):
            # Look for proper nouns / names
            for i, w in enumerate(words):
                if w[0].isupper() and i > 0:
                    span = ' '.join(words[i:min(i+4, len(words))])
                    return span
        elif re.search(r'\bwhen\b', q_lower):
            # Look for dates, years, time expressions
            date_pattern = re.search(
                r'\b(\d{4}|\d{1,2}[/-]\d{1,2}[/-]\d{2,4}|january|february|march|april|may|june|july|august|september|october|november|december)\b',
                s_lower
            )
            if date_pattern:
                return date_pattern.group()
        elif re.search(r'\bwhere\b', q_lower):
            # Look for location indicators
            loc_pattern = re.search(r'\bin\s+([A-Z][a-z]+(?:\s+[A-Z][a-z]+)*)', sentence)
            if loc_pattern:
                return loc_pattern.group(0)
        elif re.search(r'\bhow many\b|\bhow much\b', q_lower):
            # Look for numbers
            num_pattern = re.search(r'\b\d+(?:[.,]\d+)?\s*(?:percent|%|million|billion|thousand|hundred)?\b', sentence)
            if num_pattern:
                return num_pattern.group()
        elif re.search(r'\bwhat is\b|\bwhat are\b|\bwhat was\b', q_lower):
            # Extract definition-like span after "is/are/was"
            def_pattern = re.search(r'\b(?:is|are|was|were)\s+(.{10,80}?)(?:\.|,|;|$)', s_lower)
            if def_pattern:
                return def_pattern.group(1).strip()

        # Fallback: return the most relevant word cluster
        q_tokens = set(self.preprocess(question))
        best_start, best_count, window = 0, 0, 8
        for i in range(len(words) - window + 1):
            chunk = words[i:i+window]
            count = sum(1 for w in chunk if self.lemmatizer.lemmatize(w.lower()) in q_tokens)
            if count > best_count:
                best_count = count
                best_start = i
        return ' '.join(words[best_start:best_start+window])

    def highlight_answer(self, sentence, answer_span):
        if not answer_span:
            return sentence
        pattern = re.compile(re.escape(answer_span), re.IGNORECASE)
        return pattern.sub(f'<mark>{answer_span}</mark>', sentence, count=1)

    def answer(self, question, context, top_k=3):
        sentences = sent_tokenize(context)
        if not sentences:
            return None

        q_tokens = self.preprocess(question)

        # Build document frequency map
        all_tokens = []
        sent_tokens_list = []
        for s in sentences:
            st = self.preprocess(s)
            sent_tokens_list.append(st)
            all_tokens.extend(st)
        doc_freq = Counter(all_tokens)

        # Score each sentence
        scores = []
        for i, (sent, st) in enumerate(zip(sentences, sent_tokens_list)):
            score = self.tfidf_score(q_tokens, st, doc_freq, len(sentences))
            # Bonus: exact question word matches
            bonus = sum(1 for qt in q_tokens if qt in sent.lower()) * 0.15
            scores.append((score + bonus, i, sent))

        scores.sort(key=lambda x: x[0], reverse=True)

        if not scores or scores[0][0] == 0:
            return None

        # Top result
        top_score, top_idx, top_sent = scores[0]
        max_score = max(s[0] for s in scores) if scores else 1
        confidence = min(top_score / max(max_score, 0.001), 1.0)

        # Extract answer span
        answer_span = self.extract_answer_span(question, top_sent)
        highlighted = self.highlight_answer(top_sent, answer_span)

        # Top K ranked sentences
        ranked = [
            {'sentence': s[2], 'score': s[0], 'rank': i+1}
            for i, s in enumerate(scores[:top_k])
        ]

        return {
            'answer':      answer_span,
            'full_sent':   top_sent,
            'highlighted': highlighted,
            'confidence':  confidence,
            'ranked':      ranked,
            'q_tokens':    q_tokens,
        }

    def extract_keywords(self, text, n=12):
        tokens = self.preprocess(text)
        freq   = Counter(tokens)
        return [w for w, _ in freq.most_common(n)]

    def doc_stats(self, text):
        sentences = sent_tokenize(text)
        words     = word_tokenize(text)
        words_nopunct = [w for w in words if w.isalnum()]
        paragraphs = [p.strip() for p in text.split('\n\n') if p.strip()]
        return {
            'sentences':  len(sentences),
            'words':      len(words_nopunct),
            'paragraphs': max(len(paragraphs), 1),
            'chars':      len(text),
        }


# ─── PDF EXTRACTION ──────────────────────────────────────────────────────────
def extract_pdf_text(uploaded_file):
    try:
        import pdfplumber
        with pdfplumber.open(io.BytesIO(uploaded_file.read())) as pdf:
            pages = []
            for page in pdf.pages:
                text = page.extract_text()
                if text:
                    pages.append(text)
            return '\n\n'.join(pages)
    except Exception as e:
        return None


# ─── SESSION STATE ────────────────────────────────────────────────────────────
if 'history'     not in st.session_state: st.session_state.history     = []
if 'context'     not in st.session_state: st.session_state.context     = ''
if 'doc_name'    not in st.session_state: st.session_state.doc_name    = ''
if 'last_result' not in st.session_state: st.session_state.last_result = None
if 'q_count'     not in st.session_state: st.session_state.q_count     = 0

engine = QAEngine()

# ─── MASTHEAD ─────────────────────────────────────────────────────────────────
st.markdown("""
<div class="dq-masthead">
    <div style="display:flex;justify-content:space-between;align-items:flex-end">
        <div>
            <div class="dq-rule"></div>
            <div class="dq-title">Doc<em>Query</em></div>
            <div class="dq-sub">Natural Language Document Question Answering System</div>
        </div>
        <div class="dq-badge">
            <div class="dq-dot"></div>
            NLP Engine Active
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

st.markdown("<div style='height:20px'></div>", unsafe_allow_html=True)

# ─── LAYOUT ──────────────────────────────────────────────────────────────────
left_col, right_col = st.columns([1, 1], gap="small")

# ════════════════════════════════════════════════════════════════════════════
# LEFT COLUMN — Document Input
# ════════════════════════════════════════════════════════════════════════════
with left_col:
    st.markdown('<div class="dq-section"><span>01 — Document Source</span><span class="dq-section-num">INPUT</span></div>', unsafe_allow_html=True)

    tab_paste, tab_pdf = st.tabs(["PASTE TEXT", "UPLOAD PDF"])

    with tab_paste:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        pasted = st.text_area(
            "",
            placeholder="Paste any document, article, passage, or text here...",
            height=280,
            label_visibility="collapsed",
            key="paste_input"
        )
        c1, c2 = st.columns([1, 1])
        with c1:
            if st.button("LOAD DOCUMENT", use_container_width=True):
                if pasted.strip():
                    st.session_state.context  = pasted.strip()
                    st.session_state.doc_name = "Pasted Document"
                    st.session_state.last_result = None
                    st.rerun()
        with c2:
            if st.button("LOAD SAMPLE", use_container_width=True):
                st.session_state.context = """The Python programming language was created by Guido van Rossum and was first released in 1991. Python is known for its simple, readable syntax and its emphasis on code readability. It supports multiple programming paradigms, including procedural, object-oriented, and functional programming.

Python has become one of the most popular programming languages in the world. It is widely used in web development, data science, artificial intelligence, machine learning, and scientific computing. Major companies including Google, Facebook, Instagram, and Netflix use Python extensively in their systems.

The Python Software Foundation manages the development of Python. Python 3, released in 2008, introduced major improvements but was not fully backward compatible with Python 2. Python 2 reached end-of-life in January 2020. The latest major version is Python 3, which continues to receive regular updates and improvements.

Python's standard library is extensive, providing modules and functions for many common programming tasks. The Python Package Index, known as PyPI, hosts hundreds of thousands of third-party packages that extend Python's functionality. Popular libraries include NumPy for numerical computing, Pandas for data analysis, TensorFlow and PyTorch for machine learning, and Django and Flask for web development."""
                st.session_state.doc_name = "Python Programming Overview"
                st.session_state.last_result = None
                st.rerun()

    with tab_pdf:
        st.markdown("<div style='height:8px'></div>", unsafe_allow_html=True)
        uploaded = st.file_uploader(
            "Drop PDF here",
            type=['pdf'],
            label_visibility="collapsed"
        )
        if uploaded:
            if st.button("EXTRACT PDF", use_container_width=True):
                with st.spinner("Extracting text from PDF..."):
                    try:
                        import pdfplumber
                        text = extract_pdf_text(uploaded)
                        if text and text.strip():
                            st.session_state.context  = text.strip()
                            st.session_state.doc_name = uploaded.name
                            st.session_state.last_result = None
                            st.rerun()
                        else:
                            st.error("Could not extract text. PDF may be scanned/image-based.")
                    except ImportError:
                        st.error("pdfplumber not installed. Run: pip install pdfplumber")

    # Document loaded state
    if st.session_state.context:
        stats = engine.doc_stats(st.session_state.context)
        st.markdown("<div style='height:16px'></div>", unsafe_allow_html=True)
        st.markdown(f"""
        <div class="dq-stats-row">
            <div class="dq-stat">
                <div class="dq-stat-val">{stats['sentences']}</div>
                <div class="dq-stat-key">Sentences</div>
            </div>
            <div class="dq-stat">
                <div class="dq-stat-val">{stats['words']}</div>
                <div class="dq-stat-key">Words</div>
            </div>
            <div class="dq-stat">
                <div class="dq-stat-val">{stats['paragraphs']}</div>
                <div class="dq-stat-key">Paragraphs</div>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Keywords
        keywords = engine.extract_keywords(st.session_state.context)
        st.markdown('<div class="dq-section" style="margin-top:4px"><span>Document Keywords</span></div>', unsafe_allow_html=True)
        pills = ''.join([f'<span class="dq-kw">{kw}</span>' for kw in keywords])
        st.markdown(f'<div style="margin-bottom:16px">{pills}</div>', unsafe_allow_html=True)

        # Context preview
        st.markdown('<div class="dq-section"><span>Document Preview</span></div>', unsafe_allow_html=True)
        preview = st.session_state.context[:400] + ('...' if len(st.session_state.context) > 400 else '')
        st.markdown(f"""
        <div class="dq-panel" style="max-height:160px;overflow:hidden;">
            <div style="font-size:12px;color:var(--cream);opacity:0.6;line-height:1.7;font-family:var(--sans)">{preview}</div>
        </div>
        """, unsafe_allow_html=True)

        if st.button("CLEAR DOCUMENT", use_container_width=True):
            st.session_state.context     = ''
            st.session_state.doc_name    = ''
            st.session_state.last_result = None
            st.rerun()

    else:
        st.markdown("""
        <div class="dq-idle" style="margin-top:16px">
            <div class="dq-idle-title">No Document</div>
            <div class="dq-idle-sub">Paste text or upload a PDF</div>
        </div>
        """, unsafe_allow_html=True)

# ════════════════════════════════════════════════════════════════════════════
# RIGHT COLUMN — Question + Answer
# ════════════════════════════════════════════════════════════════════════════
with right_col:
    st.markdown('<div class="dq-section"><span>02 — Ask a Question</span><span class="dq-section-num">QUERY</span></div>', unsafe_allow_html=True)

    question = st.text_input(
        "",
        placeholder="What is Python? / Who created it? / When was it released?",
        label_visibility="collapsed",
        key="question_input",
        disabled=not bool(st.session_state.context)
    )

    qa1, qa2 = st.columns([1, 1])
    with qa1:
        ask_btn = st.button(
            "FIND ANSWER",
            use_container_width=True,
            disabled=not bool(st.session_state.context)
        )
    with qa2:
        top_k = st.selectbox(
            "",
            [1, 2, 3, 5],
            index=2,
            format_func=lambda x: f"Top {x} sentences",
            label_visibility="collapsed",
            disabled=not bool(st.session_state.context)
        )

    if not st.session_state.context:
        st.markdown("""
        <div class="dq-panel" style="margin-top:8px;text-align:center;padding:40px">
            <div style="font-family:var(--mono);font-size:10px;color:var(--muted);letter-spacing:3px;text-transform:uppercase">
                Load a document first
            </div>
        </div>
        """, unsafe_allow_html=True)

    # Run QA
    if ask_btn and question.strip() and st.session_state.context:
        with st.spinner("Searching document..."):
            result = engine.answer(question.strip(), st.session_state.context, top_k=top_k)

        if result:
            result['question'] = question.strip()
            st.session_state.last_result = result
            st.session_state.q_count += 1
            st.session_state.history.insert(0, {
                'question':   question.strip(),
                'answer':     result['answer'],
                'confidence': result['confidence'],
            })
            if len(st.session_state.history) > 8:
                st.session_state.history.pop()
        else:
            st.warning("No relevant answer found. Try rephrasing the question.")

    # Display result
    if st.session_state.last_result:
        r = st.session_state.last_result
        conf_pct = round(r['confidence'] * 100, 1)

        st.markdown("<div style='height:12px'></div>", unsafe_allow_html=True)
        st.markdown('<div class="dq-section"><span>03 — Answer</span><span class="dq-section-num">OUTPUT</span></div>', unsafe_allow_html=True)

        # Main answer
        st.markdown(f"""
        <div class="dq-answer-wrap">
            <div class="dq-answer-text">{r['highlighted']}</div>
            <div class="dq-confidence">
                <span class="dq-conf-label">Relevance</span>
                <div class="dq-conf-track">
                    <div class="dq-conf-fill" style="width:{conf_pct}%"></div>
                </div>
                <span class="dq-conf-val">{conf_pct}%</span>
            </div>
        </div>
        """, unsafe_allow_html=True)

        # Source sentence
        if r['full_sent'] != r['answer']:
            st.markdown(f"""
            <div class="dq-source">
                <div class="dq-source-label">Source Sentence</div>
                <div class="dq-source-text">{r['full_sent']}</div>
            </div>
            """, unsafe_allow_html=True)

        # Ranked results
        if len(r['ranked']) > 1:
            st.markdown('<div class="dq-section"><span>Ranked Evidence</span></div>', unsafe_allow_html=True)
            st.markdown('<div class="dq-panel">', unsafe_allow_html=True)
            ranked_html = ''
            for item in r['ranked']:
                ranked_html += f"""
                <div class="dq-rank-item">
                    <span class="dq-rank-num">#{item['rank']}</span>
                    <span class="dq-rank-text">{item['sentence']}</span>
                    <span class="dq-rank-score">{round(item['score'], 3)}</span>
                </div>"""
            st.markdown(ranked_html + '</div>', unsafe_allow_html=True)

    elif st.session_state.context:
        st.markdown("""
        <div class="dq-idle" style="margin-top:16px">
            <div class="dq-idle-title">Awaiting Query</div>
            <div class="dq-idle-sub">Type a question above</div>
        </div>
        """, unsafe_allow_html=True)

# ─── BOTTOM SECTION ───────────────────────────────────────────────────────────
st.markdown("<div style='height:24px'></div>", unsafe_allow_html=True)
bot_left, bot_right = st.columns([1, 1], gap="small")

with bot_left:
    st.markdown('<div class="dq-section"><span>Session Statistics</span></div>', unsafe_allow_html=True)
    st.markdown(f"""
    <div class="dq-stats-row">
        <div class="dq-stat">
            <div class="dq-stat-val">{st.session_state.q_count}</div>
            <div class="dq-stat-key">Questions Asked</div>
        </div>
        <div class="dq-stat">
            <div class="dq-stat-val">{len(st.session_state.history)}</div>
            <div class="dq-stat-key">In History</div>
        </div>
        <div class="dq-stat">
            <div class="dq-stat-val">{"Yes" if st.session_state.context else "No"}</div>
            <div class="dq-stat-key">Doc Loaded</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    st.markdown('<div class="dq-section" style="margin-top:8px"><span>How It Works</span></div>', unsafe_allow_html=True)
    st.markdown("""
    <div class="dq-panel">
        <div style="font-size:12px;color:var(--cream);opacity:0.7;line-height:1.9;font-family:var(--sans)">
            <div style="margin-bottom:8px"><span style="color:var(--amber);font-family:var(--mono);font-size:10px">01 TOKENIZE</span><br>Document is split into sentences using NLTK sentence tokenizer.</div>
            <div style="margin-bottom:8px"><span style="color:var(--amber);font-family:var(--mono);font-size:10px">02 TF-IDF SCORE</span><br>Each sentence is scored against the question using Term Frequency-Inverse Document Frequency weighting.</div>
            <div style="margin-bottom:8px"><span style="color:var(--amber);font-family:var(--mono);font-size:10px">03 RANK</span><br>Sentences are ranked by relevance score. Top sentence is selected as the answer source.</div>
            <div><span style="color:var(--amber);font-family:var(--mono);font-size:10px">04 EXTRACT</span><br>Answer span is extracted using question-type analysis (who, when, where, what, how many).</div>
        </div>
    </div>
    """, unsafe_allow_html=True)

with bot_right:
    st.markdown('<div class="dq-section"><span>Question History</span></div>', unsafe_allow_html=True)
    if st.session_state.history:
        for entry in st.session_state.history[:6]:
            conf = round(entry['confidence'] * 100, 1)
            st.markdown(f"""
            <div class="dq-hist">
                <div class="dq-hist-q">{entry['question']}</div>
                <div class="dq-hist-a">{entry['answer'][:70]}{'...' if len(entry['answer']) > 70 else ''}</div>
                <div class="dq-hist-meta">Relevance: {conf}%</div>
            </div>
            """, unsafe_allow_html=True)

        if st.button("CLEAR HISTORY", use_container_width=True):
            st.session_state.history     = []
            st.session_state.q_count     = 0
            st.session_state.last_result = None
            st.rerun()
    else:
        st.markdown("""
        <div style="color:var(--muted);font-size:12px;letter-spacing:1px;padding:24px;text-align:center;border:1px solid var(--border);font-family:var(--mono)">
            NO QUERIES YET
        </div>
        """, unsafe_allow_html=True)

# ─── FOOTER ──────────────────────────────────────────────────────────────────
st.markdown("""
<div style="border-top:1px solid #2e2818;margin-top:32px;padding:16px 48px;display:flex;justify-content:space-between;align-items:center;background:#111009">
    <div style="font-size:10px;color:#4a4030;letter-spacing:2px;font-family:'DM Mono',monospace">DOCQUERY v1.0 — CSC 309 GROUP 12</div>
    <div style="font-size:10px;color:#4a4030;letter-spacing:2px;font-family:'DM Mono',monospace">TF-IDF + NLTK + ANSWER EXTRACTION</div>
</div>
""", unsafe_allow_html=True)
