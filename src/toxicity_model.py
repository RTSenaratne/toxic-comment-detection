"""Leakage-aware multi-label comment toxicity training and inference."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

LABELS = (
    "toxic",
    "severe_toxic",
    "obscene",
    "threat",
    "insult",
    "identity_hate",
)
REQUIRED_COLUMNS = ("comment_text", *LABELS)


def load_dataset(path: str | Path) -> tuple[pd.Series, pd.DataFrame]:
    """Read the supplied CSV and return comments plus six binary targets."""
    frame = pd.read_csv(path)
    missing = [column for column in REQUIRED_COLUMNS if column not in frame.columns]
    if missing:
        raise ValueError(f"Dataset is missing required columns: {', '.join(missing)}")

    frame = frame.dropna(subset=["comment_text", *LABELS]).copy()
    X = frame["comment_text"].astype(str)
    y = frame.loc[:, LABELS].astype("int8")
    if not y.isin([0, 1]).all().all():
        raise ValueError("Every toxicity label must contain only 0 or 1")
    return X, y


def build_model() -> Pipeline:
    """Create a text-to-label pipeline whose vocabulary is learned on train data."""
    return Pipeline(
        steps=[
            (
                "tfidf",
                TfidfVectorizer(
                    lowercase=True,
                    strip_accents="unicode",
                    ngram_range=(1, 2),
                    min_df=2,
                    max_features=200_000,
                    sublinear_tf=True,
                ),
            ),
            (
                "labels",
                OneVsRestClassifier(
                    LinearSVC(class_weight="balanced", random_state=42)
                ),
            ),
        ]
    )


def train_and_evaluate(
    dataset_path: str | Path,
    model_path: str | Path,
    report_path: str | Path,
    test_size: float = 0.2,
) -> dict[str, Any]:
    """Make a holdout split, fit only on training rows, and save model and scores."""
    X, y = load_dataset(dataset_path)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=test_size, random_state=42
    )
    model = build_model()
    model.fit(X_train, y_train)
    predictions = model.predict(X_test)

    report: dict[str, Any] = {
        "split": {"test_size": test_size, "random_state": 42},
        "rows": {"train": int(len(X_train)), "test": int(len(X_test))},
        "labels": {},
    }
    for index, label in enumerate(LABELS):
        report["labels"][label] = {
            "precision": float(precision_score(y_test.iloc[:, index], predictions[:, index], zero_division=0)),
            "recall": float(recall_score(y_test.iloc[:, index], predictions[:, index], zero_division=0)),
            "f1": float(f1_score(y_test.iloc[:, index], predictions[:, index], zero_division=0)),
            "test_positive_count": int(y_test.iloc[:, index].sum()),
        }

    model_file = Path(model_path)
    report_file = Path(report_path)
    model_file.parent.mkdir(parents=True, exist_ok=True)
    report_file.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump({"model": model, "labels": LABELS}, model_file)
    report_file.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def predict_comments(model_path: str | Path, comments: list[str]) -> list[dict[str, bool]]:
    """Return independent label predictions for each input comment."""
    bundle = joblib.load(model_path)
    predictions = bundle["model"].predict(comments)
    return [
        {label: bool(value) for label, value in zip(bundle["labels"], row)}
        for row in predictions
    ]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    train_parser = commands.add_parser("train", help="train and score on a holdout split")
    train_parser.add_argument("--data", default="train2.csv")
    train_parser.add_argument("--model", default="artifacts/toxicity_model.joblib")
    train_parser.add_argument("--report", default="artifacts/holdout_metrics.json")
    predict_parser = commands.add_parser("predict", help="predict labels for supplied text")
    predict_parser.add_argument("--model", default="artifacts/toxicity_model.joblib")
    predict_parser.add_argument("text", nargs="+")
    args = parser.parse_args()

    if args.command == "train":
        metrics = train_and_evaluate(args.data, args.model, args.report)
        print(json.dumps(metrics, indent=2))
    else:
        print(json.dumps(predict_comments(args.model, args.text), indent=2))


if __name__ == "__main__":
    main()
