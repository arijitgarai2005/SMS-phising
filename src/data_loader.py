import os
import pandas as pd
from preprocess import clean_text

LABEL_MAP = {
    "ham": 0,
    "safe": 0,
    "legitimate": 0,
    "0": 0,
    "spam": 1,
    "smishing": 1,
    "phishing": 1,
    "fraud": 1,
    "1": 1,
}


def _read_csv_safe(path: str) -> pd.DataFrame:
    for enc in ("utf-8-sig", "latin-1"):
        try:
            return pd.read_csv(path, encoding=enc)
        except UnicodeDecodeError:
            continue
    return pd.read_csv(path, encoding="latin-1", errors="ignore")


def _extract_label_message(df: pd.DataFrame) -> pd.DataFrame:
    cols_lower = {c.strip().lower(): c for c in df.columns}
    if "v1" in cols_lower and "v2" in cols_lower:
        return df[[cols_lower["v1"], cols_lower["v2"]]].rename(
            columns={cols_lower["v1"]: "label", cols_lower["v2"]: "message"}
        )
    if "label" in cols_lower and "text" in cols_lower:
        return df[[cols_lower["label"], cols_lower["text"]]].rename(
            columns={cols_lower["label"]: "label", cols_lower["text"]: "message"}
        )
    if "label" in cols_lower and "message" in cols_lower:
        return df[[cols_lower["label"], cols_lower["message"]]].rename(
            columns={cols_lower["label"]: "label", cols_lower["message"]: "message"}
        )
    if "category" in cols_lower and "message" in cols_lower:
        return df[[cols_lower["category"], cols_lower["message"]]].rename(
            columns={cols_lower["category"]: "label", cols_lower["message"]: "message"}
        )
    # Fallback: use the first two columns
    out = df.iloc[:, :2].copy()
    out.columns = ["label", "message"]
    return out


def load_all_datasets() -> pd.DataFrame:
    frames = []

    for filename in ("spam.csv", "Dataset_5971.csv", "custom_scams.csv"):
        path = os.path.join("data", filename)
        if os.path.exists(path):
            raw_df = _read_csv_safe(path)
            frames.append(_extract_label_message(raw_df))

    if not frames:
        raise FileNotFoundError("No datasets found in data/ folder.")

    df = pd.concat(frames, ignore_index=True)
    df.dropna(subset=["label", "message"], inplace=True)
    df["target"] = df["label"].astype(str).str.strip().str.lower().map(LABEL_MAP)
    df.dropna(subset=["target"], inplace=True)
    df["target"] = df["target"].astype(int)

    df["clean_message"] = df["message"].apply(clean_text)
    df.drop_duplicates(subset=["clean_message"], inplace=True)
    df.reset_index(drop=True, inplace=True)
    return df