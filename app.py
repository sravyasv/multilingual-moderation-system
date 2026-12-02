import streamlit as st
import torch
import pandas as pd
import plotly.graph_objects as go
from transformers import AutoTokenizer, AutoModelForSequenceClassification
from langdetect import detect
import re
from pathlib import Path
BASE_DIR = Path(__file__).resolve().parent
st.set_page_config(
    page_title="MHSD - Severity Fusion",
    layout="wide"
)
CLASS_LABELS = {
    0: "Safe",
    1: "Offensive",
    2: "Hate / Discriminatory",
    3: "Severe Threat / Violence"
}
@st.cache_resource
def load_model():
    model_path = BASE_DIR / "Final_Model_2"
    tokenizer = AutoTokenizer.from_pretrained(model_path)
    model = AutoModelForSequenceClassification.from_pretrained(model_path)
    return tokenizer, model

tokenizer, model = load_model()
device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
model.to(device)

@st.cache_data
def load_lexicon():
    lexicon = pd.read_csv(BASE_DIR / "controversy_lexicon.csv")
    lexicon["term"] = lexicon["term"].astype(str).str.lower()
    lexicon["category"] = lexicon["category"].astype(str).str.lower()
    return lexicon

lexicon = load_lexicon()

def detect_language(text):
    text = text.strip()

    if re.search(r'[\u0C00-\u0C7F]', text):
        return "Telugu"

    if re.search(r'[\u0900-\u097F]', text):
        return "Hindi"


    if len(text.split()) < 3:
        return "English"

    try:
        lang = detect(text)
        if lang == "hi":
            return "Hindi"
        elif lang == "te":
            return "Telugu"
        else:
            return "English"
    except:
        return "English"

#Controversy Detection
def detect_controversy(text):
    text = text.lower()
    for _, row in lexicon.iterrows():
        if row["term"] in text:
            return 1, row["category"]
    return 0, None

#MODEL PREDICTION
def predict(text):
    encoding = tokenizer(
        text,
        truncation=True,
        padding=True,
        max_length=128,
        return_tensors="pt"
    )

    input_ids = encoding["input_ids"].to(device)
    attention_mask = encoding["attention_mask"].to(device)

    with torch.no_grad():
        outputs = model(input_ids=input_ids, attention_mask=attention_mask)
        probs = torch.softmax(outputs.logits, dim=1)
        pred = torch.argmax(probs, dim=1).item()
        confidence = torch.max(probs).item()

    return pred, confidence, probs.cpu().numpy().flatten()

def severity_gauge(value):
    fig = go.Figure(go.Indicator(
        mode="gauge+number",
        value=value,
        number={'font': {'size': 30}},
        gauge={
            'axis': {'range': [0, 3]},
            'bar': {'color': "white"},
            'steps': [
                {'range': [0, 1], 'color': "#22c55e"},
                {'range': [1, 2], 'color': "#eab308"},
                {'range': [2, 3], 'color': "#dc2626"},
            ],
        }
    ))

    fig.update_layout(
        height=180,
        margin=dict(l=10, r=10, t=20, b=10),
        paper_bgcolor="rgba(0,0,0,0)",
        font=dict(color="white"),
    )

    return fig


st.markdown("""
<style>

/* ---------- FIX TOP WHITE/GREY AREA ---------- */
header {
    visibility: hidden;
    height: 0px;
}

[data-testid="stAppViewContainer"] {
    background: linear-gradient(to bottom right, #0f172a, #000);
}

.block-container {
    padding-top: 3.5rem !important; 
    padding-bottom: 2rem !important;
    margin-top: 0px !important; 
    max-width: 1250px;
}

html, body, .stApp {
    color: white !important;
}

h2, h3, h4 {
    color: white !important;
}

button[data-testid="stExpanderToggle"] {
    color: white !important;
}

div[data-testid="stExpander"] {
    color: white !important;
}

.stMarkdown, .stText {
    color: white !important;
}

h1 {
    font-size: 30px;
    font-weight: 700;
    margin-bottom: 10px;
    background: linear-gradient(90deg,#06b6d4,#a855f7);
    -webkit-background-clip: text;
    -webkit-text-fill-color: transparent;
}

textarea {
    background:#0f172a !important;
    color:white !important;
    border-radius:14px !important;
    border:1px solid #334155 !important;
}

.stButton > button {
    background: linear-gradient(90deg,#7c3aed,#06b6d4);
    color:white;
    border-radius:10px;
    border:none;
    font-weight:600;
}

.card {
    background: rgba(255,255,255,0.05);
    padding:12px;
    border-radius:12px;
    border:1px solid rgba(255,255,255,0.1);
    margin-bottom:10px;
    color:white !important;
}

.badge {
    display:inline-block;
    padding:6px 12px;
    border-radius:20px;
    background:rgba(34,197,94,0.15);
    border:1px solid #22c55e;
    color:#22c55e;
    font-size:13px;
    margin-bottom:10px;
}

.alert {
    margin-top:10px;
    padding:12px;
    border-radius:10px;
    background:rgba(185,28,28,0.15);
    border:1px solid #7f1d1d;
    color:#fca5a5;
}

.success {
    margin-top:10px;
    padding:12px;
    border-radius:10px;
    background:rgba(34,197,94,0.15);
    border:1px solid #14532d;
    color:#4ade80;
}

</style>
""", unsafe_allow_html=True)


if "page" not in st.session_state:
    st.session_state.page = "home"

def go_main():
    st.session_state.page = "main"

def go_home():
    st.session_state.page = "home"

dialog_decorator = None
if hasattr(st, "dialog"):
    dialog_decorator = st.dialog
elif hasattr(st, "experimental_dialog"):
    dialog_decorator = st.experimental_dialog

if dialog_decorator:
    @dialog_decorator("Explanation & Action Required")
    def show_explanation_popup(explanation, category):
        # Using a custom div instead of the global '.card' class to ensure the !important global CSS doesn't override this
        st.markdown(f'<div style="color: #1e293b; background-color: #f1f5f9; padding: 15px; border-radius: 10px; border: 1px solid #cbd5e1; font-weight: 500; font-size: 16px; margin-bottom: 15px;">{explanation}</div>', unsafe_allow_html=True)
        st.markdown('<div style="color: #991b1b; background-color: #fef2f2; padding: 12px; border-radius: 8px; border: 1px solid #f87171; font-weight: 600;">⚠ Action Required: Please revise before publication.</div>', unsafe_allow_html=True)
        if st.button("Close"):
            st.rerun()

if st.session_state.page == "home":
    st.title("Multilingual Pre-Submission Moderation")
    st.write("Check English, Hindi, and Telugu text before posting.")
    st.button("Open moderation tool", on_click=go_main)

elif st.session_state.page == "main":
    if st.button("← Back to Home"):
        go_home()
        st.rerun()
        
    st.markdown("# Multilingual Pre-Submission Moderation Of Hate and Controversial Content with Severity-Aware Explanations")

    left_col, right_col = st.columns([1.2, 1])


    with left_col:
        st.markdown("### 💬 Post a Comment")
        user_text = st.text_area("", height=230, placeholder="Type your message here...")
        submit = st.button("Submit")

        if submit and user_text.strip():

            language = detect_language(user_text)
            model_sev, confidence, probs = predict(user_text)
            controversy_flag, category = detect_controversy(user_text)

            final_severity = max(model_sev, controversy_flag)
            confidence_percent = round(confidence * 100, 2)

            if final_severity == 0:
                st.markdown('<div class="success">✅ No harmful content flagged..</div>', unsafe_allow_html=True)
            else:
                explanation = ""

                if model_sev == 1:
                    explanation = "This comment contains offensive language."
                elif model_sev == 2:
                    explanation = "This comment contains hate or discriminatory content."
                elif model_sev == 3:
                    explanation = "Severe threat or violent content detected."

                if controversy_flag == 1:
                    if explanation:
                        explanation += f" Sensitive topic related to {category} identified."
                    else:
                        explanation = f"Sensitive topic related to {category} identified."

                if dialog_decorator:
                    show_explanation_popup(explanation, category)
                else:
                    st.warning("🚨 Explanation & Action Required")
                    st.markdown(f'<div class="card">{explanation}</div>', unsafe_allow_html=True)
                    st.markdown('<div class="alert">⚠ Action Required: Please revise before publication.</div>', unsafe_allow_html=True)


    with right_col:
        if submit and user_text.strip():

            st.plotly_chart(severity_gauge(final_severity), use_container_width=True)

            st.markdown(f'<div class="badge">🌍 Detected: {language}</div>', unsafe_allow_html=True)

            st.markdown(f'<div class="card">🧠Neural Model Confidence: <b>{confidence_percent}%</b></div>', unsafe_allow_html=True)

            if controversy_flag == 1:
                st.markdown(f'<div class="card">🛡Controversy Layer Activated – Category: <b>{category}</b></div>', unsafe_allow_html=True)
            else:
                st.markdown('<div class="card">🛡Controversy Layer: <b>Not triggered</b></div>', unsafe_allow_html=True)

            with st.expander("🔍 View Technical Diagnostics"):

                tech_left, tech_right = st.columns([1, 1])

                with tech_left:
                    st.markdown(f"""
                    <div class="card">
                    <b>Neural Model Output</b><br><br>
                    Predicted Class: {model_sev} – {CLASS_LABELS.get(model_sev)}<br>
                    Neural Confidence: {confidence_percent}%<br>
                    </div>
                    """, unsafe_allow_html=True)

                with tech_right:
                    st.markdown(f"""
                    <div class="card">
                    <b>Fusion Layer Output</b><br><br>
                    Final Severity: {final_severity} – {CLASS_LABELS.get(final_severity)}<br>
                    Fusion Strategy: Hybrid Severity Fusion (Neural + Controversy Layer)
                    </div>
                    """, unsafe_allow_html=True)

                st.markdown("#### Class Probabilities")

                prob_left, prob_right = st.columns([1, 1])
                half = len(probs) // 2

                with prob_left:
                    for i in range(half):
                        st.write(f"{CLASS_LABELS.get(i)} (Class {i}): {round(float(probs[i]),4)}")

                with prob_right:
                    for i in range(half, len(probs)):
                        st.write(f"{CLASS_LABELS.get(i)} (Class {i}): {round(float(probs[i]),4)}")
