"""Train and save the demonstration Random Forest model."""

from __future__ import annotations

from pathlib import Path

import joblib
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    precision_score,
    recall_score,
)
from sklearn.model_selection import train_test_split

from data_generator import FEATURE_COLUMNS, STATUS_LABELS, generate_training_data

MODEL_PATH = Path(__file__).resolve().parent / "models" / "machine_failure_model.pkl"


def train_and_save_model(model_path: Path = MODEL_PATH) -> dict[str, object]:
    """Train, evaluate, and persist the synthetic-data demonstration model."""
    dataset = generate_training_data()
    features = dataset[FEATURE_COLUMNS]
    labels = dataset["status"]
    x_train, x_test, y_train, y_test = train_test_split(
        features,
        labels,
        test_size=0.2,
        random_state=42,
        stratify=labels,
    )

    model = RandomForestClassifier(
        n_estimators=160,
        max_depth=12,
        min_samples_leaf=2,
        class_weight="balanced",
        random_state=42,
        n_jobs=-1,
    )
    model.fit(x_train, y_train)
    predictions = model.predict(x_test)
    metrics = {
        "accuracy": float(accuracy_score(y_test, predictions)),
        "precision_macro": float(
            precision_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "recall_macro": float(
            recall_score(y_test, predictions, average="macro", zero_division=0)
        ),
        "confusion_matrix": confusion_matrix(
            y_test, predictions, labels=STATUS_LABELS
        ).tolist(),
    }

    model_path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(
        {
            "model": model,
            "feature_columns": FEATURE_COLUMNS,
            "status_labels": STATUS_LABELS,
            "data_notice": "Synthetic demonstration data; not real industrial data.",
        },
        model_path,
    )
    return metrics


def main() -> None:
    try:
        metrics = train_and_save_model()
    except (OSError, ValueError, RuntimeError) as error:
        raise SystemExit(f"Model training failed: {error}") from error

    print(f"Saved demonstration model to: {MODEL_PATH}")
    print("Evaluation on held-out synthetic demonstration data:")
    print(f"  Accuracy:        {metrics['accuracy']:.3f}")
    print(f"  Macro precision: {metrics['precision_macro']:.3f}")
    print(f"  Macro recall:    {metrics['recall_macro']:.3f}")
    print("  Confusion matrix (rows=true, columns=predicted; Normal, Warning, Critical):")
    for row in metrics["confusion_matrix"]:
        print(f"    {row}")
    print("These metrics describe generated demo data only, not real-world performance.")


if __name__ == "__main__":
    main()
