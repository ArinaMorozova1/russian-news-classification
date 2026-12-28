
"""Evaluate the final model on the test split."""

import joblib
from sklearn.metrics import (
    accuracy_score,
    f1_score,
    classification_report,
    confusion_matrix,
    ConfusionMatrixDisplay
)
import matplotlib.pyplot as plt

from src.data_loader import load_news_data
from src.preprocessing import prepare_split


MODEL_PATH = "models/news_classifier.joblib"

CLASS_NAMES = [
    "спорт",
    "происшествия",
    "политика",
    "наука",
    "культура",
    "экономика"
]


def main():
    data = load_news_data()

    X_test, y_test = prepare_split(data["test"])

    model_bundle = joblib.load(MODEL_PATH)
    pipeline = model_bundle["pipeline"]

    predictions = pipeline.predict(X_test)

    print("\nTest results")
    print("Accuracy:", accuracy_score(y_test, predictions))
    print("Macro F1:", f1_score(
        y_test, predictions, average="macro"
    ))
    print("Weighted F1:", f1_score(
        y_test, predictions, average="weighted"
    ))

    print("\nClassification Report:")
    print(classification_report(
        y_test,
        predictions,
        target_names=CLASS_NAMES
    ))

    cm = confusion_matrix(y_test, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=CLASS_NAMES
    )

    display.plot(xticks_rotation=45, cmap="Blues")
    plt.tight_layout()

    plt.savefig(
        "reports/figures/confusion_matrix_test.png",
        dpi=300,
        bbox_inches="tight"
    )

    plt.close()

    print("\nConfusion matrix saved.")


if __name__ == "__main__":
    main()
