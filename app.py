import sys
import os
import streamlit as st

sys.path.append(os.path.join(os.path.dirname(__file__), "src"))
from predict import predict_message

st.set_page_config(page_title="Phishing Message Detector", page_icon="🛡️")
st.title("SMS & Message Phishing Detector")
st.write("Paste any SMS, WhatsApp, or chat message below to check if it is fraudulent.")

user_message = st.text_area("Message text", height=140, placeholder="e.g., URGENT: Your KYC is expired. Click http://bit.ly/verify-now to avoid account block.")

if st.button("Analyze Message", type="primary"):
    if not user_message.strip():
        st.warning("Please enter a message first.")
    else:
        result = predict_message(user_message)
        if result["is_phishing"]:
            st.error(f"Phishing / Fraud Detected — Risk Score: {result['risk_percent']}%")
        else:
            st.success(f"Safe Message — Risk Score: {result['risk_percent']}%")