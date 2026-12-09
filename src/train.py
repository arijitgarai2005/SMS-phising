import os
import joblib
import pandas as pd
from sklearn.calibration import CalibratedClassifierCV
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, f1_score
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from preprocess import clean_text


def load_data(filepath: str) -> pd.DataFrame:
    df = pd.read_csv(filepath, encoding="latin-1")
    # Kaggle spam.csv uses v1 (label) and v2 (message)
    df = df[["v1", "v2"]].rename(columns={"v1": "label", "v2": "message"})
    df.dropna(inplace=True)
    df.drop_duplicates(inplace=True)
    df["target"] = df["label"].str.strip().str.lower().map({"ham": 0, "spam": 1})
    df = df.dropna(subset=["target"])
    df["clean_message"] = df["message"].apply(clean_text)
    return df


def main():
    data_path = os.path.join("data", "spam.csv")
    df = load_data(data_path)
    print(f"Loaded {len(df)} unique messages ({int(df['target'].sum())} phishing/spam).")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    models = {
        "Naive Bayes": MultinomialNB(),
        "Logistic Regression": LogisticRegression(
            max_iter=1000, class_weight="balanced", random_state=42
        ),
        "Linear SVM": CalibratedClassifierCV(
            LinearSVC(class_weight="balanced", random_state=42)
        ),
    }

    best_name = None
    best_pipeline = None
    best_f1 = -1.0

    for name, clf in models.items():
        pipeline = Pipeline([
            ("tfidf", TfidfVectorizer(ngram_range=(1, 2), max_features=10000)),
            ("classifier", clf),
        ])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)
        score = f1_score(y_test, preds)

        print(f"\n=== {name} (F1-Score: {score:.4f}) ===")
        print(classification_report(y_test, preds, target_names=["Safe", "Phishing/Spam"]))

        if score > best_f1:
            best_f1 = score
            best_name = name
            best_pipeline = pipeline

    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "smishing_model.joblib")
    joblib.dump(best_pipeline, model_path)
    print(f"\nSaved best model ({best_name}, F1={best_f1:.4f}) to {model_path}")


if __name__ == "__main__":
    main()