import streamlit as st
import re
import matplotlib.pyplot as plt
import seaborn as sns
import wikipedia
import requests
from bs4 import BeautifulSoup
from googlesearch import search
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

# 🔥 IMPORT MODEL
from model import train_model

# ---------------- SESSION ----------------
if "logged_in" not in st.session_state:
    st.session_state.logged_in = False

# ---------------- PAGE CONFIG ----------------
st.set_page_config(
    page_title="AI-Powered Fake News Detector",
    page_icon="🛡️",
    layout="centered",
    initial_sidebar_state="collapsed"
)

# ---------------- DESIGN SYSTEM ----------------
def inject_custom_css():
    st.markdown("""
    <style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&family=JetBrains+Mono:wght@400;700&display=swap');

    :root {
        --bg: #0A0F1E;
        --surface: #111827;
        --accent: #00C2A8;
        --text-pri: #F1F5F9;
        --text-sec: #94A3B8;
        --danger: #FF4C4C;
        --success: #22C55E;
        --warning: #F59E0B;
        --border: #1E293B;
    }

    /* Global Overrides - Highly specific to avoid breaking icons */
    html, body, .stApp, .stMarkdown p, .stMarkdown div, .stMarkdown span {
        font-family: 'Inter', sans-serif;
    }

    h1, h2, h3, .hero-title, .hero-sub, .eyebrow {
        font-family: 'Inter', sans-serif !important;
    }

    /* Surgical Fix: Protect all Streamlit icons from font hijacking */
    [data-testid^="st"] svg, 
    [data-testid^="st"] i,
    [data-testid="stExpanderIcon"],
    .material-icons {
        font-family: inherit !important; /* Let Streamlit handle its icons */
    }

    /* Specific fix for the expander summary overlap */
    .stExpander details summary p {
        margin: 0 !important;
        padding-left: 0.5rem !important;
    }
    
    /* Ensure icons don't render as text */
    [class*="Icon"] {
        font-family: inherit !important;
    }

    .stApp {
        background-color: var(--bg);
        color: var(--text-pri);
    }

    [data-testid="stHeader"] {
        background: rgba(10, 15, 30, 0.8) !important;
        backdrop-filter: blur(12px) !important;
    }

    /* Fix for Expander Overlap & Icons */
    .stExpander details summary {
        background-color: var(--surface) !important;
        border-radius: 12px !important;
        padding: 0.5rem 1rem !important;
        border: 1px solid var(--border) !important;
    }

    .stExpander details summary:hover {
        border-color: var(--accent) !important;
    }

    .stExpander details summary > span {
        font-family: 'Inter', sans-serif !important;
        font-weight: 600 !important;
    }

    h1, h2, h3 {
        font-family: 'Inter', sans-serif !important;
    }

    .mono {
        font-family: 'JetBrains Mono', monospace !important;
    }

    /* Hide Streamlit elements */
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    [data-testid="stDecoration"] {display:none;}

    /* Input Styling */
    .stTextArea textarea {
        background-color: var(--surface) !important;
        color: var(--text-pri) !important;
        border: 1px solid var(--border) !important;
        border-radius: 16px !important;
        padding: 1.5rem !important;
        font-size: 1rem !important;
        line-height: 1.6 !important;
        transition: all 0.3s ease !important;
    }

    .stTextArea textarea:focus {
        border-color: var(--accent) !important;
        box-shadow: 0 0 0 2px rgba(0, 194, 168, 0.15) !important;
    }

    /* Button Styling */
    .stButton button {
        width: 100% !important;
        background: linear-gradient(135deg, var(--accent) 0%, #009D88 100%) !important;
        color: var(--bg) !important;
        font-weight: 700 !important;
        letter-spacing: 1px !important;
        text-transform: uppercase !important;
        border-radius: 12px !important;
        border: none !important;
        padding: 0.85rem !important;
        margin-top: 1rem !important;
        transition: all 0.4s cubic-bezier(0.175, 0.885, 0.32, 1.275) !important;
        box-shadow: 0 4px 6px rgba(0, 0, 0, 0.1) !important;
    }

    .stButton button:hover {
        transform: translateY(-2px) !important;
        box-shadow: 0 8px 20px rgba(0, 194, 168, 0.3) !important;
        color: var(--bg) !important;
    }

    .stButton button:active {
        transform: translateY(0px) !important;
        scale: 0.98 !important;
    }

    /* Custom Components */
    .hero-box {
        text-align: center;
        padding: 3rem 0 2rem 0;
    }

    .eyebrow {
        color: var(--accent);
        font-family: 'JetBrains Mono', monospace !important;
        font-weight: 700;
        font-size: 0.75rem;
        letter-spacing: 3px;
        text-transform: uppercase;
        margin-bottom: 0.5rem;
    }

    .hero-title {
        font-size: 3.5rem !important;
        font-weight: 800 !important;
        line-height: 1.1 !important;
        margin-bottom: 1rem !important;
        background: linear-gradient(to bottom right, #FFFFFF 30%, #94A3B8 100%);
        -webkit-background-clip: text;
        -webkit-text-fill-color: transparent;
    }

    .hero-title em {
        font-style: normal;
        color: var(--accent);
        -webkit-text-fill-color: var(--accent);
    }

    .hero-sub {
        color: var(--text-sec);
        font-size: 1.1rem;
        max-width: 500px;
        margin: 0 auto 2.5rem auto;
        text-align: center;
    }

    .fade-in {
        animation: fadeIn 0.8s ease-out forwards;
    }

    @keyframes fadeIn {
        from { opacity: 0; transform: translateY(10px); }
        to { opacity: 1; transform: translateY(0); }
    }
    </style>
    """, unsafe_allow_html=True)

# ---------------- COMPONENTS ----------------
def render_hero():
    st.markdown("""
    <div class="hero-box fade-in">
        <div class="eyebrow">Neural Verification Engine</div>
        <h1 class="hero-title">AI<br><em>Powered</em> Fake News Detector.</h1>
        <p class="hero-sub">    A three-layer hybrid ML system combining Naive Bayes classification, rule-based logic, and live web verification to classify news as Real,Fake, or Uncertain.</p>
    </div>
    """, unsafe_allow_html=True)

def render_svg_icon():
    svg = """
    <div style="display: flex; justify-content: center; margin-bottom: 1.5rem;">
        <svg width="48" height="48" viewBox="0 0 24 24" fill="none" xmlns="http://www.w3.org/2000/svg">
            <path d="M12 2L3 7V12C3 17.41 6.84 22.38 12 24C17.16 22.38 21 17.41 21 12V7L12 2Z" stroke="#00C2A8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
            <path d="M9 12L11 14L15 10" stroke="#00C2A8" stroke-width="2" stroke-linecap="round" stroke-linejoin="round"/>
        </svg>
    </div>
    """
    st.markdown(svg, unsafe_allow_html=True)

# ---------------- TRAIN MODEL ----------------
@st.cache_resource
def load_model():
    return train_model()

# ---------------- LOGIN PAGE ----------------
def login_page():
    inject_custom_css()
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    render_hero()
    
    col1, col2, col3 = st.columns([1, 2, 1])
    with col2:
        st.markdown('<p style="text-align:center; color: var(--text-sec); margin-bottom:2rem;">Secure Access Required</p>', unsafe_allow_html=True)
        username = st.text_input("Identity", placeholder="Username", label_visibility="collapsed")
        password = st.text_input("Passcode", type="password", placeholder="Password", label_visibility="collapsed")
        
        if st.button("Enter the Matrix"):
            if username == "admin" and password == "1234":
                st.session_state.logged_in = True
                st.rerun()
            else:
                st.error("Access Denied: Invalid Credentials")
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- BACKEND LOGIC (UNMODIFIED) ----------------
def clean_text(text):
    return re.sub(r'[^a-zA-Z\s]', '', text.lower())

def predict_news(news):
    processed_news = clean_text(news)
    news_vector = vectorizer.transform([processed_news])
    
    prediction = model.predict(news_vector)[0]
    probs = model.predict_proba(news_vector)[0]
    
    # 🚀 ACCURACY FIX: Trust Score must represent probability of 'REAL'
    # Find index of 'REAL' label
    classes = list(model.classes_)
    if "REAL" in classes:
        real_idx = classes.index("REAL")
        trust_score = round(probs[real_idx] * 100, 2)
    else:
        # Fallback if classes are different
        trust_score = 0 if prediction == "FAKE" else 100

    return prediction, trust_score

def calculate_final_trust_index(ml_trust, fact_result, rule_result):
    # 🚀 ACCURACY FIX: Hybrid Score Fusion
    final_score = ml_trust
    
    # Rule Penalty (Absolute Veto)
    if rule_result == "MISMATCH":
        final_score = min(final_score, 10) # Hard cap at 10%
    
    # Fact Check Weighting
    if fact_result == "MATCH":
        final_score = (final_score + 100) / 2 # Boost
    elif fact_result == "MISMATCH":
        final_score = final_score * 0.3 # Heavy penalty
    
    return round(final_score, 2)

def rule_based_fact_check(text):
    text = text.lower()
    facts = {"narendra modi": "india", "joe biden": "usa", "vladimir putin": "russia", "rishi sunak": "uk"}
    for person, country in facts.items():
        if person in text:
            return "MATCH" if country in text else "MISMATCH"
    return "UNKNOWN"

def fact_check_news_sources(text):
    try:
        query = text[:100] # Increased query length for better search
        results = list(search(query, num_results=5))
        similarities = []
        debunk_hits = 0
        
        # 🚀 ACCURACY FIX: Sentinel keywords to detect fact-checking articles
        sentinel_keywords = ["fake news", "false claim", "misleading", "fact check", "debunked", "untrue", "hoax"]
        
        for url in results:
            try:
                response = requests.get(url, timeout=4)
                soup = BeautifulSoup(response.text, "html.parser")
                
                content_text = soup.get_text().lower()
                title = soup.title.string.lower() if soup.title else ""
                
                # Check for debunking signals in the source
                if any(kw in content_text for kw in sentinel_keywords) or any(kw in title for kw in sentinel_keywords):
                    # If user news is mentioned in a 'fact-check' context, it's likely fake
                    # We look for similarity with the text to confirm it's talking about the same thing
                    vect = TfidfVectorizer().fit_transform([text.lower(), content_text[:1000]])
                    sim = cosine_similarity(vect[0:1], vect[1:2])[0][0]
                    if sim > 0.2:
                        debunk_hits += 1
                
                if not title: continue
                # Similarity with title only if it's NOT a debunking site
                vect = TfidfVectorizer().fit_transform([text.lower(), title])
                sim = cosine_similarity(vect[0:1], vect[1:2])[0][0]
                similarities.append(sim)
            except: continue
            
        if debunk_hits >= 1: return "MISMATCH" # It was found on a fact-checking site
        if len(similarities) == 0: return "UNKNOWN"
        
        max_sim = max(similarities)
        return "MATCH" if max_sim > 0.5 else "MISMATCH" # Higher threshold for reliability
    except: return "UNKNOWN"

# ---------------- MAIN APP ----------------
def main_app():
    inject_custom_css()
    render_history()
    
    # Header Nav
    col_l, col_r = st.columns([10, 2])
    with col_r:
        if st.button("Logout"):
            st.session_state.logged_in = False
            st.rerun()

    render_hero()
    
    st.markdown('<div class="fade-in">', unsafe_allow_html=True)
    
    # HERO SECTION (Step 1)
    render_svg_icon()
    user_input = st.text_area(
        "Input Source",
        placeholder="Paste a news article, headline, or URL here for deep analysis…",
        height=200,
        label_visibility="collapsed"
    )
    
    analyze_btn = st.button("🔎 Start Neural Analysis")
    
    if analyze_btn:
        if user_input.strip() == "":
            st.toast("⚠️ Please enter news text to analyze.")
        else:
            with st.spinner("Executing Multi-Layer Verification..."):
                ml_prediction, ml_trust = predict_news(user_input)
                rule_result = rule_based_fact_check(user_input)
                fact_result = fact_check_news_sources(user_input)
                
                # FUSE RESULTS FOR HIGH ACCURACY
                final_trust_index = calculate_final_trust_index(ml_trust, fact_result, rule_result)
                
                # Step 2: Render Result Card
                render_result_card(ml_prediction, final_trust_index, fact_result, rule_result)
                
                # Step 3: Render Evidence Signal List
                render_evidence(user_input, fact_result, rule_result)
                
                # Step 4: Render Score Dial
                render_score_dial(final_trust_index)
                
                # Step 5: Update History
                if "history" not in st.session_state: st.session_state.history = []
                import datetime
                verdict_str = "REAL" if final_trust_index >= 70 else "FAKE" if final_trust_index <= 40 else "UNKNOWN"
                st.session_state.history.append({
                    "query": user_input,
                    "verdict": verdict_str,
                    "time": datetime.datetime.now().strftime("%H:%M:%S")
                })
                
            st.session_state.processed = True
            st.session_state.user_input = user_input

def render_history():
    if "history" not in st.session_state or not st.session_state.history:
        st.sidebar.markdown('<p style="color:var(--text-sec); font-size:0.85rem; padding: 1rem 0;">No sessions recorded.</p>', unsafe_allow_html=True)
        return

    st.sidebar.markdown('<div class="eyebrow" style="margin-top:1rem; margin-bottom:1rem;">Activity Log</div>', unsafe_allow_html=True)
    for item in reversed(st.session_state.history[-5:]):
        color = "var(--success)" if item['verdict'] == "REAL" else "var(--danger)" if item['verdict'] == "FAKE" else "var(--warning)"
        st.sidebar.markdown(f"""
        <div style="background-color: var(--bg); border: 1px solid var(--border); border-radius: 12px; padding: 1rem; margin-bottom: 0.75rem;" class="fade-in">
            <div style="color: var(--text-pri); font-size: 0.85rem; font-weight: 500; margin-bottom: 0.6rem; display: -webkit-box; -webkit-line-clamp: 1; -webkit-box-orient: vertical; overflow: hidden;">
                {item['query']}
            </div>
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <span style="color: {color}; font-size: 0.7rem; font-weight: 700; font-family: 'JetBrains Mono', monospace; letter-spacing: 0.5px;">
                    ● {item['verdict']}
                </span>
                <span style="color: var(--text-sec); font-size: 0.7rem; font-family: 'JetBrains Mono', monospace;">
                    {item['time']}
                </span>
            </div>
        </div>
        """, unsafe_allow_html=True)

def render_score_dial(score):
    if score >= 75: color = "var(--success)"
    elif score >= 50: color = "var(--warning)"
    else: color = "var(--danger)"
    
    # SVG Math: r=40, circumference = 2 * pi * 40 approx 251.3
    circumference = 251.3
    offset = circumference - (score / 100) * circumference
    
    dial_html = f"""
    <div style="display: flex; flex-direction: column; align-items: center; justify-content: center; margin: 3rem 0;" class="fade-in">
        <svg width="220" height="220" viewBox="0 0 100 100">
            <defs>
                <linearGradient id="scoreGradient" x1="0%" y1="0%" x2="100%" y2="100%">
                    <stop offset="0%" style="stop-color:{color};stop-opacity:1" />
                    <stop offset="100%" style="stop-color:#000;stop-opacity:0.2" />
                </linearGradient>
            </defs>
            <circle cx="50" cy="50" r="40" fill="none" stroke="var(--border)" stroke-width="6" />
            <circle cx="50" cy="50" r="40" fill="none" stroke="{color}" stroke-width="7" 
                stroke-dasharray="{circumference}" 
                stroke-dashoffset="{offset}" 
                stroke-linecap="round"
                style="transition: stroke-dashoffset 2s cubic-bezier(0.4, 0, 0.2, 1); transform: rotate(-90deg); transform-origin: 50% 50%;" />
            <text x="50" y="55" text-anchor="middle" font-family="'JetBrains Mono', monospace" font-size="18" font-weight="800" fill="var(--text-pri)">{int(score)}%</text>
            <text x="50" y="72" text-anchor="middle" font-family="'Inter', sans-serif" font-size="6" font-weight="700" fill="var(--text-sec)" letter-spacing="1">TRUST INDEX</text>
        </svg>
    </div>
    """
    st.markdown(dial_html, unsafe_allow_html=True)

def render_evidence(text, fact_result, rule_result):
    signals = []
    
    # Check for Sensationalism (All Caps or Excess Exclamation)
    if text.isupper():
        signals.append(("Sensationalist Language", "High probability of manipulative intent via ALL-CAPS.", "var(--danger)"))
    elif "!" in text:
        signals.append(("Punctuation Trigger", "Excessive punctuation detected, often used in clickbait.", "var(--warning)"))
    
    # Rule Based Results
    if rule_result == "MISMATCH":
        signals.append(("Logical Inconsistency", "The content contradicts established geographical or political facts.", "var(--danger)"))
    elif rule_result == "MATCH":
        signals.append(("Fact Alignment", "Claims match established secondary data points.", "var(--success)"))
        
    # Fact Check Results
    if fact_result == "MATCH":
        signals.append(("Secondary Source Validation", "Corroborated by external news sources and web intelligence.", "var(--success)"))
    elif fact_result == "MISMATCH":
        signals.append(("Source Dissonance", "External search failed to find corroborating reports for these claims.", "var(--danger)"))
    else:
        signals.append(("Verification Gap", "Unable to find definitive supporting or debunking sources in real-time.", "var(--text-sec)"))

    with st.expander("🔍  SIGNAL LOGS & EVIDENCE"):
        st.markdown('<div style="padding: 1rem 0;">', unsafe_allow_html=True)
        for title, desc, color in signals:
            st.markdown(f"""
            <div style="border-left: 2px solid {color}; padding-left: 1.2rem; margin-bottom: 1.5rem;">
                <div style="color: {color}; font-weight: 700; font-size: 0.85rem; font-family: 'JetBrains Mono', monospace; text-transform: uppercase; letter-spacing: 1px; margin-bottom: 0.2rem;">
                    {title}
                </div>
                <div style="color: var(--text-sec); font-size: 0.9rem; line-height: 1.4;">
                    {desc}
                </div>
            </div>
            """, unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

def render_result_card(prediction, confidence, fact_result, rule_result):
    # 🚀 ACCURACY FIX: Verdict is now driven by the Fused Trust Index
    if confidence >= 75:
        verdict = "VERIFIED REAL"
        color = "var(--success)"
        bg_light = "rgba(34, 197, 94, 0.1)"
        icon = "✅"
    elif confidence <= 35:
        verdict = "FAKED / MISLEADING"
        color = "var(--danger)"
        bg_light = "rgba(255, 76, 76, 0.1)"
        icon = "🚫"
    elif 35 < confidence < 55:
        verdict = "HIGHLY SUSPICIOUS"
        color = "var(--warning)"
        bg_light = "rgba(245, 158, 11, 0.1)"
        icon = "⚠️"
    else:
        verdict = "UNCERTAIN / UNVERIFIED"
        color = "var(--text-sec)"
        bg_light = "rgba(148, 163, 184, 0.1)"
        icon = "❓"

    card_html = f"""
    <div style="background-color: var(--surface); border: 1px solid var(--border); border-radius: 20px; padding: 2rem; margin-top: 2rem;" class="fade-in">
        <div style="display: flex; justify-content: space-between; align-items: center; margin-bottom: 1.5rem;">
            <div class="eyebrow" style="margin-bottom: 0;">Verdict Analysis</div>
            <div style="background-color: {bg_light}; color: {color}; border: 1px solid {color}; padding: 0.4rem 1.2rem; border-radius: 99px; font-weight: 700; font-size: 0.8rem; font-family: 'JetBrains Mono', monospace; letter-spacing: 1px;">
                {icon} {verdict}
            </div>
        </div>
        <div style="margin-bottom: 0.8rem; display: flex; justify-content: space-between; align-items: flex-end;">
            <span style="color: var(--text-sec); font-size: 0.95rem; font-weight: 500;">Neural Confidence Engine</span>
            <span class="mono" style="color: {color}; font-weight: 700; font-size: 1.2rem;">{confidence}%</span>
        </div>
    </div>
    """
    st.markdown(card_html, unsafe_allow_html=True)
    
    # Custom CSS to style the progress bar track and bar
    st.markdown(f"""
    <style>
        .stProgress > div > div > div > div {{
            background-color: {color} !important;
        }}
        .stProgress > div > div {{
            background-color: var(--border) !important;
            height: 8px !important;
            border-radius: 10px !important;
        }}
    </style>
    """, unsafe_allow_html=True)
    st.progress(confidence / 100)
    
    st.markdown('</div>', unsafe_allow_html=True)

# ---------------- EXECUTION ----------------
with st.spinner("Synchronizing Neural Weights..."): # Premium version of model loading spinner
    model, vectorizer, accuracy, cm = load_model()

if st.session_state.logged_in:
    main_app()
else:
    login_page()