import re

def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower().strip()
    # Preserve key phishing indicators as tokens
    text = re.sub(r"(http|https|www)\S+", " <URL> ", text)
    text = re.sub(r"\b[\w\.-]+@[\w\.-]+\.\w+\b", " <EMAIL> ", text)
    text = re.sub(r"(₹|\$|£|€|rs\.?|inr)\s*\d+[\d,\.]*", " <MONEY> ", text)
    text = re.sub(r"\b\d{4,}\b", " <LONGNUM> ", text)
    text = re.sub(r"\d+", " <NUM> ", text)
    # Remove extra punctuation while keeping our <TOKENS>
    text = re.sub(r"[^a-z0-9<>\s]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text