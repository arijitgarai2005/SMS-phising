import os
import joblib
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from preprocess import clean_text


def main():
    # Load and clean dataset (same split as train.py so test data stays unseen)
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

    model = joblib.load(os.path.join("models", "smishing_model.joblib"))
    preds = model.predict(X_test)

    acc = accuracy_score(y_test, preds) * 100
    prec = precision_score(y_test, preds) * 100
    rec = recall_score(y_test, preds) * 100
    f1 = f1_score(y_test, preds) * 100

    print("\n===== MODEL PERFORMANCE (TEST SET) =====")
    print(f"Accuracy  : {acc:.2f}%")
    print(f"Precision : {prec:.2f}%")
    print(f"Recall    : {rec:.2f}%")
    print(f"F1-Score  : {f1:.2f}%")

    print("\n===== CLASSIFICATION REPORT =====")
    print(classification_report(y_test, preds, target_names=["Safe", "Phishing"]))

    cm = confusion_matrix(y_test, preds)
    print("===== CONFUSION MATRIX =====")
    print(f"Correctly flagged Safe     (TN): {cm[0][0]}")
    print(f"False Alarms               (FP): {cm[0][1]}")
    print(f"Missed Phishing            (FN): {cm[1][0]}")
    print(f"Correctly caught Phishing  (TP): {cm[1][1]}\n")


if __name__ == "__main__":
    main()