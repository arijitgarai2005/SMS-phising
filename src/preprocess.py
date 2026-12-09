import re
import numpy as np

URGENCY_PATTERN = re.compile(
    r"\b(urgent|immediately|expire|expired|blocked|suspended|kyc|verify|claim|won|winner|prize|free|otp|penalty|disconnected|click|reward|cashback)\b"
)


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()

    text = re.sub(
        r"(https?://\S+|www\.\S+|\b(?:bit\.ly|tinyurl\.com|t\.co|wa\.me)/\S+|\b[a-z0-9-]+\.(?:xyz|top|club|info|co|in|net|com)/\S*)",
        " tok_url ",
        text,
    )
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " tok_email ", text)
    text = re.sub(r"(₹|\$|£|€|rs\.?|inr)\s*\d+[\d,\.]*", " tok_money ", text)
    text = re.sub(r"\b\d{5,}\b", " tok_longnum ", text)
    text = re.sub(r"[^a-z0-9_\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text


def extract_cyber_features(texts) -> np.ndarray:
    rows = []
    for t in texts:
        s = str(t)
        rows.append([
            s.count("tok_url"),
            s.count("tok_money"),
            s.count("tok_longnum"),
            s.count("tok_email"),
            len(URGENCY_PATTERN.findall(s)),
            len(s.split()),
        ])
    return np.array(rows, dtype=float)