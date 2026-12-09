import os
import re
import sys
from datetime import datetime

import pandas as pd
import streamlit as st
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import get_model, predict_message
from preprocess import clean_text

st.set_page_config(
    page_title="Ari Secure | Phishing Message Detector",
    page_icon="🛡️",
    layout="wide",
)

# Custom Cybersecurity SOC Styling
st.markdown(
    """
    <style>
        .stApp {
            background-color: #0b1120;
            color: #e2e8f0;
        }
        [data-testid="stSidebar"] {
            background-color: #0f172a;
            border-right: 1px solid #1e293b;
        }
        .cyber-header {
            background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
            border: 1px solid #0ea5e9;
            border-radius: 12px;
            padding: 20px 24px;
            margin-bottom: 20px;
            box-shadow: 0 0 18px rgba(14, 165, 233, 0.15);
        }
        .cyber-title {
            font-size: 2rem;
            font-weight: 700;
            color: #38bdf8;
            margin: 0;
            letter-spacing: 0.5px;
        }
        .cyber-sub {
            color: #94a3b8;
            font-size: 0.95rem;
            margin-top: 6px;
        }
        .verdict-danger {
            background-color: rgba(239, 68, 68, 0.14);
            border: 1px solid #ef4444;
            border-left: 6px solid #ef4444;
            border-radius: 10px;
            padding: 16px 20px;
            color: #fecaca;
            margin-top: 12px;
        }
        .verdict-warn {
            background-color: rgba(245, 158, 11, 0.14);
            border: 1px solid #f59e0b;
            border-left: 6px solid #f59e0b;
            border-radius: 10px;
            padding: 16px 20px;
            color: #fde68a;
            margin-top: 12px;
        }
        .verdict-safe {
            background-color: rgba(16, 185, 129, 0.14);
            border: 1px solid #10b981;
            border-left: 6px solid #10b981;
            border-radius: 10px;
            padding: 16px 20px;
            color: #a7f3d0;
            margin-top: 12px;
        }
        .flag-pill {
            display: inline-block;
            background-color: rgba(239, 68, 68, 0.2);
            border: 1px solid #f87171;
            color: #fca5a5;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.82rem;
            margin: 4px 6px 4px 0;
        }
        .safe-pill {
            display: inline-block;
            background-color: rgba(16, 185, 129, 0.2);
            border: 1px solid #34d399;
            color: #6ee7b7;
            padding: 4px 10px;
            border-radius: 999px;
            font-size: 0.82rem;
            margin: 4px 6px 4px 0;
        }
        [data-testid="stMetric"] {
            background-color: #111827;
            border: 1px solid #1f2937;
            border-radius: 10px;
            padding: 12px 16px;
        }
        [data-testid="stMetricLabel"] {
            color: #94a3b8 !important;
        }
        [data-testid="stMetricValue"] {
            color: #38bdf8 !important;
        }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_data
def load_evaluation_stats():
    df = pd.read_csv(os.path.join("data", "spam.csv"), encoding="latin-1")
    df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df["target"] = df["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["target"])
    df["clean_message"] = df["message"].apply(clean_text)

    _, X_test, _, y_test = train_test_split(
        df["clean_message"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    model = get_model()
    preds = model.predict(X_test)
    cm = confusion_matrix(y_test, preds)

    return {
        "total_messages": len(df),
        "phishing_count": int(df["target"].sum()),
        "safe_count": int((df["target"] == 0).sum()),
        "test_size": len(y_test),
        "accuracy": accuracy_score(y_test, preds) * 100,
        "precision": precision_score(y_test, preds) * 100,
        "recall": recall_score(y_test, preds) * 100,
        "f1": f1_score(y_test, preds) * 100,
        "tn": int(cm[0][0]),
        "fp": int(cm[0][1]),
        "fn": int(cm[1][0]),
        "tp": int(cm[1][1]),
    }


def extract_red_flags(text: str) -> list:
    flags = []
    lower = text.lower()
    if re.search(r"(http|https|www|bit\.ly|tinyurl|t\.co)\S*", lower):
        flags.append("Suspicious URL / Short Link")
    if re.search(r"(₹|\$|£|€|rs\.?|inr)\s*\d+", lower):
        flags.append("Money / Financial Amount")
    if re.search(r"\b(urgent|immediately|expire|expired|blocked|suspended|last warning|act now)\b", lower):
        flags.append("Urgency / Fear Tactic")
    if re.search(r"\b(kyc|otp|bank|upi|pan|aadhaar|account|verify|login|password)\b", lower):
        flags.append("Account / Credential Bait")
    if re.search(r"\b(won|winner|prize|lottery|reward|cashback|free|claim)\b", lower):
        flags.append("Prize / Reward Lure")
    if re.search(r"\b\d{6,}\b", lower):
        flags.append("Phone / Reference Number")
    return flags


# Session State Initialization
if "msg_input" not in st.session_state:
    st.session_state["msg_input"] = ""
if "scan_history" not in st.session_state:
    st.session_state["scan_history"] = []


def set_sample(text: str):
    st.session_state["msg_input"] = text


stats = load_evaluation_stats()

# Sidebar: System & Dataset Telemetry
with st.sidebar:
    st.markdown("### 🛡️ Ari Secure Telemetry")
    st.success("Status: Engine Online")
    st.caption("Pipeline: TF-IDF (1-2 n-grams) + Calibrated ML Classifier")

    st.markdown("### 📊 Dataset Overview")
    st.write(f"**Unique Messages:** {stats['total_messages']:,}")
    st.write(f"**Safe (Ham):** {stats['safe_count']:,}")
    st.write(f"**Phishing / Spam:** {stats['phishing_count']:,}")
    st.write(f"**Held-Out Test Set:** {stats['test_size']:,} (20%)")

    st.markdown("### 🎯 Confusion Matrix (Test Set)")
    cm_df = pd.DataFrame(
        {
            "Pred Safe": [stats["tn"], stats["fn"]],
            "Pred Phishing": [stats["fp"], stats["tp"]],
        },
        index=["Actual Safe", "Actual Phishing"],
    )
    st.table(cm_df)

    if st.button("Clear Scan History", use_container_width=True):
        st.session_state["scan_history"] = []

# Top Banner
st.markdown(
    """
    <div class="cyber-header">
        <p class="cyber-title">🛡️ Ari Secure — AI Phishing Message Detector</p>
        <p class="cyber-sub">Real-time SMS & chat threat intelligence powered by Natural Language Processing and Machine Learning</p>
    </div>
    """,
    unsafe_allow_html=True,
)

# Model Performance Metrics Row
m1, m2, m3, m4 = st.columns(4)
m1.metric("Model Accuracy", f"{stats['accuracy']:.2f}%")
m2.metric("F1-Score (Primary)", f"{stats['f1']:.2f}%")
m3.metric("Precision", f"{stats['precision']:.2f}%")
m4.metric("Recall (Detection Rate)", f"{stats['recall']:.2f}%")

st.markdown("#### Quick Demo Samples")
b1, b2, b3, b4 = st.columns(4)
b1.button(
    "🚨 Bank KYC Scam",
    use_container_width=True,
    on_click=set_sample,
    args=("URGENT: Your bank account will be blocked today. Update KYC immediately at http://bit.ly/kyc-verify-now or call 9876543210.",),
)
b2.button(
    "🎁 Prize / Lottery Scam",
    use_container_width=True,
    on_click=set_sample,
    args=("CONGRATULATIONS! You have WON a FREE cash prize of Rs. 50,000. Claim your reward now: www.claim-lucky-bonus.xyz",),
)
b3.button(
    "✅ Safe Personal Message",
    use_container_width=True,
    on_click=set_sample,
    args=("Hey, are we still meeting at the college lab at 3 pm to finish our final year presentation slides?",),
)
b4.button(
    "🧹 Clear Input",
    use_container_width=True,
    on_click=set_sample,
    args=("",),
)

# Main Scanner & Analysis Layout
left_col, right_col = st.columns([1.3, 1])

with left_col:
    st.markdown("#### 🔍 Message Threat Scanner")
    user_message = st.text_area(
        "Paste an SMS, WhatsApp, or email snippet to inspect:",
        key="msg_input",
        height=160,
        placeholder="Paste suspicious message here...",
    )
    analyze_clicked = st.button("Scan Message for Threats", type="primary", use_container_width=True)

with right_col:
    st.markdown("#### 📡 Threat Intelligence Report")
    if analyze_clicked:
        if not user_message.strip():
            st.warning("Enter or select a message to scan.")
        else:
            result = predict_message(user_message)
            risk = result["risk_percent"]
            flags = extract_red_flags(user_message)
            cleaned_preview = clean_text(user_message)

            if risk >= 70:
                threat_level = "CRITICAL THREAT"
                st.markdown(
                    f"""
                    <div class="verdict-danger">
                        <strong>🚨 {threat_level} — PHISHING / FRAUD DETECTED</strong><br>
                        Confidence / Risk Score: <strong>{risk:.2f}%</strong><br>
                        Recommendation: Do not click links, share OTPs, or reply to this sender.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            elif risk >= 40:
                threat_level = "SUSPICIOUS"
                st.markdown(
                    f"""
                    <div class="verdict-warn">
                        <strong>⚠️ {threat_level} — VERIFY BEFORE ACTING</strong><br>
                        Confidence / Risk Score: <strong>{risk:.2f}%</strong><br>
                        Recommendation: Confirm through the official app or website before taking action.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )
            else:
                threat_level = "SAFE"
                st.markdown(
                    f"""
                    <div class="verdict-safe">
                        <strong>✅ {threat_level} — NO PHISHING PATTERNS DETECTED</strong><br>
                        Risk Score: <strong>{risk:.2f}%</strong><br>
                        Recommendation: Message appears legitimate.
                    </div>
                    """,
                    unsafe_allow_html=True,
                )

            st.write("")
            st.caption(f"Threat Risk Meter: {risk:.2f}%")
            st.progress(min(max(int(round(risk)), 0), 100))

            st.markdown("**Detected Red Flags:**")
            if flags:
                pills_html = "".join(f'<span class="flag-pill">⚑ {f}</span>' for f in flags)
                st.markdown(pills_html, unsafe_allow_html=True)
            else:
                st.markdown('<span class="safe-pill">✓ No common social-engineering triggers found</span>', unsafe_allow_html=True)

            with st.expander("View Preprocessed Tokens (What the ML Model Sees)"):
                st.code(cleaned_preview, language="text")

            # Log to session history
            st.session_state["scan_history"].insert(
                0,
                {
                    "Time": datetime.now().strftime("%H:%M:%S"),
                    "Verdict": threat_level,
                    "Risk (%)": round(risk, 2),
                    "Red Flags": ", ".join(flags) if flags else "None",
                    "Message": user_message[:80] + ("..." if len(user_message) > 80 else ""),
                },
            )
    else:
        st.info("Select a quick demo sample or paste a message on the left, then click **Scan Message for Threats**.")

# Recent Scan History Table
if st.session_state["scan_history"]:
    st.markdown("#### 🗂️ Recent Scan Log (This Session)")
    st.dataframe(
        pd.DataFrame(st.session_state["scan_history"]),
        use_container_width=True,
        hide_index=True,
    )