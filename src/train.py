import os
import joblib
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import VotingClassifier
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split
from sklearn.pipeline import FeatureUnion, Pipeline
from sklearn.preprocessing import FunctionTransformer, StandardScaler
from sklearn.svm import LinearSVC

from data_loader import load_all_datasets
from preprocess import extract_cyber_features


def build_features() -> FeatureUnion:
    cyber_pipe = Pipeline([
        ("extract", FunctionTransformer(extract_cyber_features, validate=False)),
        ("scale", StandardScaler()),
    ])

    return FeatureUnion(
        transformer_list=[
            (
                "word_tfidf",
                TfidfVectorizer(
                    ngram_range=(1, 2),
                    min_df=2,
                    sublinear_tf=True,
                    max_features=20000,
                ),
            ),
            (
                "char_tfidf",
                TfidfVectorizer(
                    analyzer="char_wb",
                    ngram_range=(3, 5),
                    min_df=3,
                    sublinear_tf=True,
                    max_features=20000,
                ),
            ),
            ("cyber_stats", cyber_pipe),
        ],
        transformer_weights={
            "word_tfidf": 1.0,
            "char_tfidf": 0.35,
            "cyber_stats": 0.7,
        },
    )


def main():
    df = load_all_datasets()
    total = len(df)
    phishing = int(df["target"].sum())
    print(f"Loaded {total} unique messages ({phishing} phishing/spam, {total - phishing} safe).")

    X_train, X_test, y_train, y_test = train_test_split(
        df["clean_message"],
        df["target"],
        test_size=0.2,
        random_state=42,
        stratify=df["target"],
    )

    log_reg = LogisticRegression(C=6.0, solver="liblinear", max_iter=1000, random_state=42)
    svm_sig = CalibratedClassifierCV(
        LinearSVC(C=1.0, random_state=42),
        method="sigmoid",
        cv=5,
    )
    voting_ensemble = VotingClassifier(
        estimators=[
            ("logreg", log_reg),
            ("svm", svm_sig),
        ],
        voting="soft",
    )

    models = {
        "Logistic Regression": log_reg,
        "Linear SVM (Sigmoid)": svm_sig,
        "Soft Voting (LogReg + SVM)": voting_ensemble,
    }

    best_name = None
    best_pipeline = None
    best_f1 = -1.0

    for name, clf in models.items():
        pipeline = Pipeline([
            ("features", build_features()),
            ("classifier", clf),
        ])
        pipeline.fit(X_train, y_train)
        preds = pipeline.predict(X_test)

        acc = accuracy_score(y_test, preds) * 100
        prec = precision_score(y_test, preds) * 100
        rec = recall_score(y_test, preds) * 100
        f1 = f1_score(y_test, preds) * 100

        print(
            f"\n=== {name} ===\n"
            f"Accuracy: {acc:.2f}% | Precision: {prec:.2f}% | Recall: {rec:.2f}% | F1-Score: {f1:.2f}%"
        )
        print(classification_report(y_test, preds, target_names=["Safe", "Phishing/Spam"]))

        if f1 > best_f1:
            best_f1 = f1
            best_name = name
            best_pipeline = pipeline

    os.makedirs("models", exist_ok=True)
    model_path = os.path.join("models", "smishing_model.joblib")
    joblib.dump(best_pipeline, model_path)
    print(f"\nSaved best model: {best_name} (F1={best_f1:.2f}%) -> {model_path}")


if __name__ == "__main__":
    main()