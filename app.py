"""app.py - TextShield: Major Project Web Application (News, SMS, Email & Image Threat Detector)."""
import json
from datetime import datetime
from pathlib import Path

import joblib
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from analyzer import (
    analyze_email,
    create_demo_image,
    extract_text_from_image,
    get_top_model_words,
    predict_with_explainability,
)

st.set_page_config(
    page_title="TextShield | Fake News, Spam & Phishing Detector",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ---- Custom Styling --------------------------------------------------------
st.markdown(
    """
    <style>
    .block-container {
        padding-top: 1.4rem;
        padding-bottom: 2.5rem;
        max-width: 1220px;
    }
    .hero-banner {
        background: linear-gradient(135deg, #0f172a 0%, #1e3a8a 55%, #312e81 100%);
        padding: 1.8rem 2.2rem;
        border-radius: 16px;
        color: #f8fafc;
        margin-bottom: 1.4rem;
        border: 1px solid rgba(255, 255, 255, 0.12);
        box-shadow: 0 12px 30px rgba(15, 23, 42, 0.22);
    }
    .hero-title {
        font-size: 2.1rem;
        font-weight: 800;
        margin: 0 0 0.35rem 0;
        letter-spacing: -0.02em;
        color: #ffffff;
    }
    .hero-subtitle {
        font-size: 1.02rem;
        color: #cbd5e1;
        margin: 0 0 0.9rem 0;
    }
    .badge-row {
        display: flex;
        flex-wrap: wrap;
        gap: 0.5rem;
    }
    .tech-badge {
        background: rgba(255, 255, 255, 0.12);
        border: 1px solid rgba(255, 255, 255, 0.2);
        color: #e2e8f0;
        padding: 0.24rem 0.7rem;
        border-radius: 999px;
        font-size: 0.78rem;
        font-weight: 600;
    }
    .verdict-card-danger {
        background: linear-gradient(135deg, #450a0a 0%, #7f1d1d 100%);
        color: #fef2f2;
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        border-left: 6px solid #ef4444;
        box-shadow: 0 8px 20px rgba(127, 29, 29, 0.22);
        margin-bottom: 1rem;
    }
    .verdict-card-safe {
        background: linear-gradient(135deg, #052e16 0%, #14532d 100%);
        color: #f0fdf4;
        padding: 1.25rem 1.5rem;
        border-radius: 14px;
        border-left: 6px solid #22c55e;
        box-shadow: 0 8px 20px rgba(20, 83, 45, 0.22);
        margin-bottom: 1rem;
    }
    .verdict-heading {
        font-size: 1.35rem;
        font-weight: 700;
        margin: 0 0 0.3rem 0;
    }
    .verdict-sub {
        font-size: 0.94rem;
        opacity: 0.92;
        margin: 0;
    }
    .audit-card {
        background: rgba(148, 163, 184, 0.08);
        border: 1px solid rgba(148, 163, 184, 0.24);
        border-radius: 12px;
        padding: 1rem 1.1rem;
        height: 100%;
    }
    .audit-title {
        font-size: 0.85rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        opacity: 0.75;
        margin-bottom: 0.35rem;
    }
    .chip-red {
        display: inline-block;
        background: rgba(239, 68, 68, 0.15);
        color: #f87171;
        border: 1px solid rgba(239, 68, 68, 0.4);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem 0.25rem 0.2rem 0;
    }
    .chip-green {
        display: inline-block;
        background: rgba(34, 197, 94, 0.15);
        color: #4ade80;
        border: 1px solid rgba(34, 197, 94, 0.4);
        padding: 0.22rem 0.65rem;
        border-radius: 999px;
        font-size: 0.82rem;
        font-weight: 600;
        margin: 0.2rem 0.25rem 0.2rem 0;
    }
    .sidebar-box {
        background: rgba(148, 163, 184, 0.09);
        border: 1px solid rgba(148, 163, 184, 0.22);
        border-radius: 12px;
        padding: 0.9rem 1rem;
        margin-bottom: 0.9rem;
        font-size: 0.88rem;
    }
    </style>
    """,
    unsafe_allow_html=True,
)


# ---- Load Model & Metrics --------------------------------------------------
@st.cache_resource
def load_files():
    model = joblib.load("model.pkl")
    vectorizer = joblib.load("vectorizer.pkl")
    return model, vectorizer


@st.cache_data
def load_metrics():
    metrics_path = Path("model_metrics.json")
    if metrics_path.exists():
        return json.loads(metrics_path.read_text(encoding="utf-8"))
    return None


try:
    model, vectorizer = load_files()
except FileNotFoundError:
    st.error("Model files (`model.pkl` / `vectorizer.pkl`) not found. Please run `python train.py` first.")
    st.stop()

metrics_data = load_metrics()

if "history" not in st.session_state:
    st.session_state["history"] = []
if "news_input" not in st.session_state:
    st.session_state["news_input"] = ""
if "email_sender" not in st.session_state:
    st.session_state["email_sender"] = ""
if "email_subject" not in st.session_state:
    st.session_state["email_subject"] = ""
if "email_body" not in st.session_state:
    st.session_state["email_body"] = ""
if "demo_image_bytes" not in st.session_state:
    st.session_state["demo_image_bytes"] = None
if "demo_image_name" not in st.session_state:
    st.session_state["demo_image_name"] = ""


def add_history(mode, snippet, label, confidence):
    short = snippet.strip().replace("\n", " ")
    if len(short) > 48:
        short = short[:45] + "..."
    st.session_state["history"].insert(
        0,
        {
            "time": datetime.now().strftime("%H:%M:%S"),
            "mode": mode,
            "snippet": short or "(empty)",
            "label": label,
            "confidence": confidence,
        },
    )
    st.session_state["history"] = st.session_state["history"][:8]


def build_confidence_gauge(prob_suspicious, title_text="Suspicious Risk Score"):
    color = "#ef4444" if prob_suspicious >= 50 else "#22c55e"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=prob_suspicious,
            number={"suffix": "%", "font": {"size": 30}},
            title={"text": title_text, "font": {"size": 15}},
            gauge={
                "axis": {"range": [0, 100]},
                "bar": {"color": color},
                "steps": [
                    {"range": [0, 40], "color": "rgba(34, 197, 94, 0.18)"},
                    {"range": [40, 65], "color": "rgba(234, 179, 8, 0.18)"},
                    {"range": [65, 100], "color": "rgba(239, 68, 68, 0.18)"},
                ],
                "threshold": {"line": {"color": "#94a3b8", "width": 2}, "thickness": 0.75, "value": 50},
            },
        )
    )
    fig.update_layout(height=230, margin=dict(l=20, r=20, t=42, b=10), paper_bgcolor="rgba(0,0,0,0)")
    return fig


def render_prediction_dashboard(result, context_label="Text Analysis"):
    if result["cleaned_word_count"] < 3:
        st.info("Text is very short after cleaning (fewer than 3 keywords), so confidence may be less reliable.")

    col_card, col_gauge = st.columns([1.45, 1])
    with col_card:
        if result["pred"] == 1:
            st.markdown(
                f"""
                <div class="verdict-card-danger">
                    <div class="verdict-heading">🚨 Suspicious Content Detected ({result['confidence']}% Confidence)</div>
                    <p class="verdict-sub">
                        {context_label} shows strong linguistic patterns associated with fake news, spam, or phishing.
                        Avoid clicking unknown links or sharing sensitive details.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )
        else:
            st.markdown(
                f"""
                <div class="verdict-card-safe">
                    <div class="verdict-heading">✅ Looks Genuine ({result['confidence']}% Confidence)</div>
                    <p class="verdict-sub">
                        {context_label} matches genuine news or legitimate communication patterns.
                        Always cross-check important claims with trusted official sources.
                    </p>
                </div>
                """,
                unsafe_allow_html=True,
            )

        p_col1, p_col2 = st.columns(2)
        p_col1.metric("Genuine Probability", f"{result['prob_genuine']}%")
        p_col2.metric("Suspicious Probability", f"{result['prob_suspicious']}%")

        sig = result["signals"]
        s1, s2, s3, s4 = st.columns(4)
        s1.metric("Word Count", sig["word_count"])
        s2.metric("Links Found", len(sig["urls"]))
        s3.metric("Urgency Cues", len(sig["urgency_hits"]))
        s4.metric("Bait / Reward Cues", len(sig["reward_hits"]))

    with col_gauge:
        st.plotly_chart(
            build_confidence_gauge(result["prob_suspicious"], "Suspicious Probability"),
            width="stretch",
            key=f"gauge_{context_label}_{datetime.now().timestamp()}",
        )

    # Explainable AI section
    with st.expander("🔍 Explainable AI: Why did TextShield make this decision?", expanded=True):
        ex1, ex2 = st.columns(2)
        with ex1:
            st.markdown("**Words pushing toward Suspicious**")
            if result["suspicious_drivers"]:
                chips = "".join(
                    f'<span class="chip-red">{w} (+{s:.2f})</span>'
                    for w, s in result["suspicious_drivers"]
                )
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.caption("No suspicious-weighted stems detected in vocabulary.")

        with ex2:
            st.markdown("**Words pushing toward Genuine**")
            if result["genuine_drivers"]:
                chips = "".join(
                    f'<span class="chip-green">{w} (-{s:.2f})</span>'
                    for w, s in result["genuine_drivers"]
                )
                st.markdown(chips, unsafe_allow_html=True)
            else:
                st.caption("No genuine-weighted stems detected in vocabulary.")

        if sig["urls"] or sig["credential_hits"] or sig["money_mentions"]:
            st.markdown("---")
            if sig["urls"]:
                st.write("**Detected URLs:**", ", ".join(sig["urls"]))
            if sig["credential_hits"]:
                st.write("**Sensitive / Credential Keywords:**", ", ".join(sig["credential_hits"]))
            if sig["money_mentions"]:
                st.write("**Money / Quantity Mentions:**", ", ".join(sig["money_mentions"]))

        st.caption(f"**Preprocessed tokens fed to TF-IDF:** `{result['cleaned'] or '(empty)'}`")


# ---- Sidebar ---------------------------------------------------------------
with st.sidebar:
    st.markdown("### 🛡️ TextShield")
    st.markdown(
        """
        <div class="sidebar-box">
            <strong>MCA Major Project</strong><br>
            <b>Developer:</b> Utkarsh Jain (25MCAN0241)<br>
            <b>Guide:</b> Ms. Shefali Khandelwal<br>
            <b>Institute:</b> JECRC University, Jaipur
        </div>
        """,
        unsafe_allow_html=True,
    )

    if metrics_data:
        st.markdown("#### ⚙️ Model Status")
        m1, m2 = st.columns(2)
        m1.metric("Accuracy", f"{metrics_data['accuracy'] * 100:.1f}%")
        m2.metric("Vocab Size", metrics_data["vocab_size"])
        st.caption(
            f"Trained on **{metrics_data['train_rows']}** rows • Tested on **{metrics_data['test_rows']}** rows"
        )

    st.markdown("#### 🕒 Recent Scans")
    if st.session_state["history"]:
        for item in st.session_state["history"]:
            icon = "🚨" if item["label"] == "Suspicious" else "✅"
            st.markdown(
                f"{icon} **[{item['mode']}]** {item['label']} ({item['confidence']}%)  \n"
                f"<small style='opacity:0.75'>{item['time']} — {item['snippet']}</small>",
                unsafe_allow_html=True,
            )
        if st.button("Clear History", width="stretch"):
            st.session_state["history"] = []
            st.rerun()
    else:
        st.caption("No scans yet. Run a text, email, or image check to log history.")


# ---- Hero Header -----------------------------------------------------------
st.markdown(
    """
    <div class="hero-banner">
        <div class="hero-title">🛡️ TextShield — AI Fake News, Spam &amp; Phishing Detector</div>
        <div class="hero-subtitle">
            Multi-channel threat screening for News, SMS, Emails, and Screenshots using NLP, TF-IDF, Logistic Regression, and Built-in OCR.
        </div>
        <div class="badge-row">
            <span class="tech-badge">📰 Fake News &amp; SMS</span>
            <span class="tech-badge">📧 Email Phishing Audit</span>
            <span class="tech-badge">🖼️ Image OCR Scanner</span>
            <span class="tech-badge">🔍 Explainable AI Weights</span>
            <span class="tech-badge">📊 Live Model Analytics</span>
        </div>
    </div>
    """,
    unsafe_allow_html=True,
)

# ---- Main Tabs -------------------------------------------------------------
tab_news, tab_email, tab_image, tab_analytics = st.tabs(
    [
        "📰 News & SMS Analyzer",
        "📧 Email Phishing Detector",
        "🖼️ Image / Screenshot Predictor",
        "📊 Model Insights & Batch Scan",
    ]
)

# ==== TAB 1: NEWS & SMS ANALYZER ============================================
with tab_news:
    st.subheader("Analyze News Articles, Headlines, or SMS Messages")
    st.caption("Try a one-click sample below or paste your own English text.")

    q1, q2, q3, q4 = st.columns(4)
    if q1.button("🚨 Spam SMS", width="stretch"):
        st.session_state["news_input"] = (
            "Congratulations! You have won a free prize. Click http://claim-now.com to claim your reward."
        )
    if q2.button("⚠️ Fake News", width="stretch"):
        st.session_state["news_input"] = (
            "Breaking: scientists confirm drinking hot water cures all diseases, doctors hide the truth from media."
        )
    if q3.button("✅ Genuine News", width="stretch"):
        st.session_state["news_input"] = (
            "The state government announced new rules for public transport on Monday, officials said."
        )
    if q4.button("💬 Normal Message", width="stretch"):
        st.session_state["news_input"] = (
            "Hi, the AI class has been moved to 4 pm tomorrow. Please bring the project report."
        )

    user_text = st.text_area(
        "Paste news paragraph, headline, or SMS here",
        key="news_input",
        height=170,
        placeholder="Paste suspicious news, WhatsApp forward, or SMS message...",
    )

    b1, b2, _ = st.columns([1.2, 0.8, 4])
    check_clicked = b1.button("🔍 Analyze Text", type="primary", width="stretch")
    if b2.button("🧹 Clear", width="stretch"):
        st.session_state["news_input"] = ""
        st.rerun()

    if check_clicked:
        if user_text.strip() == "":
            st.warning("Please enter some text.")
        else:
            res = predict_with_explainability(user_text, model, vectorizer)
            add_history("News/SMS", user_text, res["label"], res["confidence"])
            render_prediction_dashboard(res, context_label="This text")


# ==== TAB 2: EMAIL PHISHING & SPAM DETECTOR =================================
with tab_email:
    st.subheader("Email Phishing, Scam & Spam Detector")
    st.caption(
        "Combines the trained ML classifier with sender domain checks, subject urgency inspection, and link/credential heuristics."
    )

    e1, e2, e3 = st.columns(3)
    if e1.button("🎣 Phishing Bank Alert", width="stretch"):
        st.session_state["email_sender"] = "security@hdfc-verify88.gmail.com"
        st.session_state["email_subject"] = "URGENT: Your HDFC Bank account has been suspended"
        st.session_state["email_body"] = (
            "Dear customer, we detected unusual login activity on your account. "
            "Verify your password and OTP immediately at http://auth-check-412.com within 24 hours "
            "to avoid permanent account suspension."
        )
    if e2.button("🎁 Lottery Scam Email", width="stretch"):
        st.session_state["email_sender"] = "rewards@international-claim99.com"
        st.session_state["email_subject"] = "Congratulations! Unclaimed Lottery Reward of 50000 USD"
        st.session_state["email_body"] = (
            "Your email address was selected as our lucky winner! Reply immediately with your "
            "bank account number and phone details to claim your free prize today."
        )
    if e3.button("💼 Genuine University Email", width="stretch"):
        st.session_state["email_sender"] = "coordinator@jecrcu.edu.in"
        st.session_state["email_subject"] = "MCA Major Project Review Schedule"
        st.session_state["email_body"] = (
            "Dear students, please submit your project report before Friday at 11 am in the computer lab. "
            "Each team will get ten minutes to demonstrate the working application."
        )

    es1, es2 = st.columns([1, 1.4])
    sender_input = es1.text_input(
        "Sender Email Address (Optional)",
        key="email_sender",
        placeholder="e.g., alerts@paypal-verify12.com",
    )
    subject_input = es2.text_input(
        "Email Subject",
        key="email_subject",
        placeholder="e.g., Action Required: Verify your account",
    )
    body_input = st.text_area(
        "Email Body",
        key="email_body",
        height=170,
        placeholder="Paste the full email content here...",
    )

    if st.button("🛡️ Scan Email", type="primary"):
        if subject_input.strip() == "" and body_input.strip() == "":
            st.warning("Please enter at least an email subject or body.")
        else:
            email_res = analyze_email(sender_input, subject_input, body_input, model, vectorizer)
            ml_res = email_res["ml"]
            verdict_label = "Suspicious" if email_res["is_suspicious"] else "Genuine"
            add_history("Email", subject_input or body_input, verdict_label, email_res["combined_risk"] if email_res["is_suspicious"] else ml_res["confidence"])

            ec1, ec2 = st.columns([1.45, 1])
            with ec1:
                if email_res["is_suspicious"]:
                    st.markdown(
                        f"""
                        <div class="verdict-card-danger">
                            <div class="verdict-heading">🎣 Phishing / Spam Email Risk ({email_res['combined_risk']}% Risk)</div>
                            <p class="verdict-sub">
                                This email exhibits phishing, urgency, or spam indicators. Do not click links, download attachments, or share OTP/passwords.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )
                else:
                    st.markdown(
                        f"""
                        <div class="verdict-card-safe">
                            <div class="verdict-heading">✅ Legitimate Email ({ml_res['prob_genuine']}% Genuine)</div>
                            <p class="verdict-sub">
                                No major spam or phishing red flags were detected in the subject, sender, or body.
                            </p>
                        </div>
                        """,
                        unsafe_allow_html=True,
                    )

                a1, a2, a3 = st.columns(3)
                with a1:
                    sender_state = "⚠️ Flagged" if email_res["sender_suspicious"] else ("✅ Clean" if sender_input.strip() else "ℹ️ Not Provided")
                    st.markdown(
                        f'<div class="audit-card"><div class="audit-title">Sender Audit</div><b>{sender_state}</b><br><small>{sender_input or "No address entered"}</small></div>',
                        unsafe_allow_html=True,
                    )
                with a2:
                    subj_state = "⚠️ Urgent/Bait" if email_res["subject_suspicious"] else "✅ Neutral"
                    st.markdown(
                        f'<div class="audit-card"><div class="audit-title">Subject Audit</div><b>{subj_state}</b><br><small>{subject_input or "No subject"}</small></div>',
                        unsafe_allow_html=True,
                    )
                with a3:
                    link_count = len(email_res["links_found"])
                    link_state = f"⚠️ {link_count} Link(s)" if link_count else "✅ No Links"
                    st.markdown(
                        f'<div class="audit-card"><div class="audit-title">Link Inspection</div><b>{link_state}</b><br><small>{"Inspect domain carefully" if link_count else "No external URLs"}</small></div>',
                        unsafe_allow_html=True,
                    )

                if email_res["flags"]:
                    st.markdown("#### 🚩 Security Audit Findings")
                    for flag in email_res["flags"]:
                        st.write(f"- {flag}")

            with ec2:
                st.plotly_chart(
                    build_confidence_gauge(email_res["combined_risk"], "Combined Phishing Risk"),
                    width="stretch",
                    key="email_risk_gauge",
                )

            with st.expander("🔍 Explainable AI: Email Word Drivers"):
                d1, d2 = st.columns(2)
                with d1:
                    st.markdown("**Suspicious Drivers**")
                    if ml_res["suspicious_drivers"]:
                        st.markdown(
                            "".join(f'<span class="chip-red">{w} (+{s:.2f})</span>' for w, s in ml_res["suspicious_drivers"]),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.caption("None")
                with d2:
                    st.markdown("**Genuine Drivers**")
                    if ml_res["genuine_drivers"]:
                        st.markdown(
                            "".join(f'<span class="chip-green">{w} (-{s:.2f})</span>' for w, s in ml_res["genuine_drivers"]),
                            unsafe_allow_html=True,
                        )
                    else:
                        st.caption("None")


# ==== TAB 3: IMAGE / SCREENSHOT PREDICTOR ===================================
with tab_image:
    st.subheader("Image & Screenshot Fake News / Spam Predictor")
    st.caption(
        "Upload a screenshot of an SMS, WhatsApp forward, news headline, or email — TextShield extracts text with built-in OCR and runs AI threat classification."
    )

    d1, d2, d3 = st.columns(3)
    if d1.button("📸 Demo: Spam SMS Image", width="stretch"):
        st.session_state["demo_image_bytes"] = create_demo_image("spam_sms")
        st.session_state["demo_image_name"] = "demo_spam_sms.png"
    if d2.button("📸 Demo: Fake News Image", width="stretch"):
        st.session_state["demo_image_bytes"] = create_demo_image("fake_news")
        st.session_state["demo_image_name"] = "demo_fake_news.png"
    if d3.button("📸 Demo: Genuine News Image", width="stretch"):
        st.session_state["demo_image_bytes"] = create_demo_image("genuine_news")
        st.session_state["demo_image_name"] = "demo_genuine_news.png"

    uploaded_file = st.file_uploader(
        "Upload an image or screenshot (PNG, JPG, JPEG, BMP, WEBP)",
        type=["png", "jpg", "jpeg", "bmp", "webp"],
    )

    active_bytes = None
    active_name = ""
    if uploaded_file is not None:
        active_bytes = uploaded_file.read()
        active_name = uploaded_file.name
    elif st.session_state["demo_image_bytes"] is not None:
        active_bytes = st.session_state["demo_image_bytes"]
        active_name = st.session_state["demo_image_name"]

    if active_bytes is not None:
        img_col, res_col = st.columns([1, 1.35])
        with img_col:
            st.image(active_bytes, caption=f"Preview: {active_name}", width="stretch")

        with st.spinner("Running OCR text extraction..."):
            extracted_text, img_info, ocr_err = extract_text_from_image(active_bytes)

        with img_col:
            st.caption(
                f"Format: `{img_info['format']}` • Resolution: `{img_info['width']} x {img_info['height']}` • Mode: `{img_info['mode']}`"
            )

        with res_col:
            if ocr_err:
                st.warning(f"OCR notice: {ocr_err}")
            st.markdown("**Extracted Text (OCR Output — editable before re-check)**")
            ocr_text_box = st.text_area(
                "Extracted text",
                value=extracted_text,
                height=130,
                label_visibility="collapsed",
                key=f"ocr_edit_{active_name}",
            )

        if ocr_text_box.strip():
            img_res = predict_with_explainability(ocr_text_box, model, vectorizer)
            add_history("Image OCR", ocr_text_box, img_res["label"], img_res["confidence"])
            st.markdown("---")
            render_prediction_dashboard(img_res, context_label="Extracted image text")
        else:
            st.info("No readable text was detected in this image. Try a clearer screenshot or type the text manually.")
    else:
        st.info("Upload a screenshot above or click one of the **Demo Image** buttons to test Image Prediction right away.")


# ==== TAB 4: MODEL INSIGHTS & BATCH SCAN ====================================
with tab_analytics:
    st.subheader("Model Performance, Explainability & Batch Scanner")

    if metrics_data:
        k1, k2, k3, k4 = st.columns(4)
        k1.metric("Unique Dataset Rows", metrics_data["total_rows"])
        k2.metric("Test Accuracy", f"{metrics_data['accuracy'] * 100:.2f}%")
        k3.metric("Suspicious F1-Score", f"{metrics_data['f1_suspicious']:.2f}")
        k4.metric("TF-IDF Vocabulary", metrics_data["vocab_size"])

        c1, c2 = st.columns(2)
        with c1:
            cm = metrics_data["confusion_matrix"]
            fig_cm = go.Figure(
                data=go.Heatmap(
                    z=cm,
                    x=["Predicted Genuine (0)", "Predicted Suspicious (1)"],
                    y=["Actual Genuine (0)", "Actual Suspicious (1)"],
                    text=cm,
                    texttemplate="%{text}",
                    colorscale="Blues",
                    showscale=False,
                )
            )
            fig_cm.update_layout(title="Test Set Confusion Matrix", height=320, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_cm, width="stretch")

        with c2:
            fig_dist = go.Figure(
                data=[
                    go.Bar(
                        x=["Genuine (0)", "Suspicious (1)"],
                        y=[metrics_data["genuine_count"], metrics_data["suspicious_count"]],
                        marker_color=["#22c55e", "#ef4444"],
                        text=[metrics_data["genuine_count"], metrics_data["suspicious_count"]],
                        textposition="auto",
                    )
                ]
            )
            fig_dist.update_layout(title="Dataset Class Distribution (After Deduplication)", height=320, margin=dict(l=20, r=20, t=50, b=20))
            st.plotly_chart(fig_dist, width="stretch")

    # Top global feature weights
    top_susp, top_gen = get_top_model_words(model, vectorizer, top_n=10)
    w1, w2 = st.columns(2)
    with w1:
        fig_s = go.Figure(
            go.Bar(
                x=[w[1] for w in top_susp][::-1],
                y=[w[0] for w in top_susp][::-1],
                orientation="h",
                marker_color="#ef4444",
            )
        )
        fig_s.update_layout(title="Top 10 Suspicious Indicator Stems", height=340, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_s, width="stretch")
    with w2:
        fig_g = go.Figure(
            go.Bar(
                x=[abs(w[1]) for w in top_gen][::-1],
                y=[w[0] for w in top_gen][::-1],
                orientation="h",
                marker_color="#22c55e",
            )
        )
        fig_g.update_layout(title="Top 10 Genuine Indicator Stems", height=340, margin=dict(l=20, r=20, t=50, b=20))
        st.plotly_chart(fig_g, width="stretch")

    st.markdown("---")
    st.markdown("#### 📋 Batch Multi-Message Scanner")
    st.caption("Paste multiple messages (one per line) to classify them all at once and export a CSV report.")
    batch_default = (
        "Congratulations! You have won a free iPhone. Click http://claim-101.com now.\n"
        "The university will publish semester results on Friday.\n"
        "URGENT: Verify your bank password immediately or your account will be blocked.\n"
        "Hi, tomorrow's AI lecture is moved to 11 am in hall 3."
    )
    batch_text = st.text_area("Messages (one per line)", value=batch_default, height=130)
    if st.button("⚡ Run Batch Scan"):
        lines = [line.strip() for line in batch_text.splitlines() if line.strip()]
        if not lines:
            st.warning("Please enter at least one line.")
        else:
            rows = []
            for line in lines:
                r = predict_with_explainability(line, model, vectorizer)
                rows.append(
                    {
                        "Text": line,
                        "Prediction": r["label"],
                        "Confidence (%)": r["confidence"],
                        "Suspicious Prob (%)": r["prob_suspicious"],
                        "Links Found": len(r["signals"]["urls"]),
                    }
                )
            df_batch = pd.DataFrame(rows)
            st.dataframe(df_batch, width="stretch")
            st.download_button(
                "⬇️ Download Results CSV",
                data=df_batch.to_csv(index=False).encode("utf-8"),
                file_name="textshield_batch_results.csv",
                mime="text/csv",
            )

st.caption(
    "Disclaimer: TextShield outputs statistical ML predictions based on linguistic patterns, not verified facts. "
    "Always verify critical news or financial messages with trusted official sources."
)
