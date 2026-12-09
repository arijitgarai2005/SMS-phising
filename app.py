import os
import sys
import pandas as pd
import streamlit as st
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import get_model, predict_message
from preprocess import clean_text

st.set_page_config(page_title="Phishing Message Detector", page_icon="🛡️")
st.title("SMS & Message Phishing Detector")


@st.cache_data
def get_model_metrics():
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

    return {
        "accuracy": accuracy_score(y_test, preds) * 100,
        "precision": precision_score(y_test, preds) * 100,
        "recall": recall_score(y_test, preds) * 100,
        "f1": f1_score(y_test, preds) * 100,
    }


metrics = get_model_metrics()
st.subheader("Model Performance (Test Set)")
col1, col2, col3, col4 = st.columns(4)
col1.metric("Accuracy", f"{metrics['accuracy']:.2f}%")
col2.metric("Precision", f"{metrics['precision']:.2f}%")
col3.metric("Recall", f"{metrics['recall']:.2f}%")
col4.metric("F1-Score", f"{metrics['f1']:.2f}%")

st.subheader("Test a Message")
user_message = st.text_area(
    "Message text",
    height=140,
    placeholder="e.g., URGENT: Your KYC is expired. Click http://bit.ly/verify-now to avoid account block.",
)

if st.button("Analyze Message", type="primary"):
    if not user_message.strip():
        st.warning("Please enter a message first.")
    else:
        result = predict_message(user_message)
        if result["is_phishing"]:
            st.error(f"Phishing / Fraud Detected — Risk Score: {result['risk_percent']}%")
        else:
            st.success(f"Safe Message — Risk Score: {result['risk_percent']}%")