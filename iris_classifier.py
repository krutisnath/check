"""
iris_classifier.py
A simple Iris flower classifier using scikit-learn.
Demonstrates model training, evaluation, and serialization.
"""

import json
import os

import joblib
import numpy as np
from sklearn.datasets import load_iris
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC


MODELS_DIR = os.path.join(os.path.dirname(__file__), "..", "models")
DATA_DIR   = os.path.join(os.path.dirname(__file__), "..", "data")


def load_data():
    """Load the Iris dataset and split into train/test."""
    iris = load_iris()
    X, y = iris.data, iris.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train size: {len(X_train)}  |  Test size: {len(X_test)}")
    return X_train, X_test, y_train, y_test, iris.target_names


def build_pipeline() -> Pipeline:
    """Build a simple preprocessing + SVM pipeline."""
    return Pipeline([
        ("scaler", StandardScaler()),
        ("clf",    SVC(kernel="rbf", C=1.0, gamma="scale", probability=True)),
    ])


def train(X_train, y_train) -> Pipeline:
    """Fit the pipeline on training data."""
    pipeline = build_pipeline()
    pipeline.fit(X_train, y_train)
    print("Model trained successfully.")
    return pipeline


def evaluate(pipeline: Pipeline, X_test, y_test, target_names):
    """Print classification metrics and return a metrics dict."""
    y_pred = pipeline.predict(X_test)
    report = classification_report(y_test, y_pred, target_names=target_names, output_dict=True)

    print("\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=target_names))

    print("=== Confusion Matrix ===")
    print(confusion_matrix(y_test, y_pred))

    return report


def save_artifacts(pipeline: Pipeline, metrics: dict):
    """Persist model (.joblib) and metrics (.json) to the models/ directory."""
    os.makedirs(MODELS_DIR, exist_ok=True)

    model_path   = os.path.join(MODELS_DIR, "iris_svm.joblib")
    metrics_path = os.path.join(MODELS_DIR, "metrics.json")

    # .joblib is tracked via Git LFS (see .gitattributes)
    joblib.dump(pipeline, model_path)
    print(f"Model saved  → {model_path}")

    # Plain JSON — normal Git tracking
    with open(metrics_path, "w") as f:
        json.dump(metrics, f, indent=2)
    print(f"Metrics saved → {metrics_path}")


def save_sample_predictions(pipeline: Pipeline, X_test, y_test, target_names):
    """Save a small CSV of predictions for inspection."""
    os.makedirs(DATA_DIR, exist_ok=True)

    y_pred  = pipeline.predict(X_test)
    proba   = pipeline.predict_proba(X_test)

    rows = ["sepal_length,sepal_width,petal_length,petal_width,actual,predicted,confidence"]
    for i, (x, actual, pred) in enumerate(zip(X_test, y_test, y_pred)):
        conf = round(float(np.max(proba[i])), 4)
        rows.append(
            f"{x[0]},{x[1]},{x[2]},{x[3]},"
            f"{target_names[actual]},{target_names[pred]},{conf}"
        )

    csv_path = os.path.join(DATA_DIR, "predictions.csv")
    with open(csv_path, "w") as f:
        f.write("\n".join(rows))
    # NOTE: *.csv is tracked with Git LFS per .gitattributes
    print(f"Predictions saved → {csv_path}")


def main():
    X_train, X_test, y_train, y_test, target_names = load_data()
    pipeline = train(X_train, y_train)
    metrics  = evaluate(pipeline, X_test, y_test, target_names)
    save_artifacts(pipeline, metrics)
    save_sample_predictions(pipeline, X_test, y_test, target_names)
    print("\nAll done! 🎉")


if __name__ == "__main__":
    main()
