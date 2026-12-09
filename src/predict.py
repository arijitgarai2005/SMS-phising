import os
import joblib
from preprocess import clean_text

MODEL_PATH = os.path.join("models", "smishing_model.joblib")
_model = None


def get_model():
    global _model
    if _model is None:
        _model = joblib.load(MODEL_PATH)
    return _model


def predict_message(text: str) -> dict:
    model = get_model()
    cleaned = clean_text(text)
    pred = int(model.predict([cleaned])[0])
    probs = model.predict_proba([cleaned])[0]
    risk_score = float(probs[1]) * 100

    return {
        "label": "Phishing / Fraud" if pred == 1 else "Safe",
        "is_phishing": bool(pred == 1),
        "risk_percent": round(risk_score, 2),
    }


if __name__ == "__main__":
    print("Ari Secure Phishing Detector (type 'exit' to quit)\n")
    while True:
        msg = input("Enter message: ")
        if msg.lower() == "exit":
            break
        result = predict_message(msg)
        print(f"Result: {result['label']} (Risk: {result['risk_percent']}%)\n")