from sklearn.svm import LinearSVC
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
from src.vectorization import create_tfidf_vectorizer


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

    X_train, y_train = prepare_split(data["train"])
    X_val, y_val = prepare_split(data["validation"])

    min_df_values = [1, 2, 5]

    for min_df in min_df_values:
        experiment_name = f"min_df_{min_df}"
        print(f"\n{'=' * 50}")
        print(f"Experiment: {experiment_name}")
        print(f"min_df: {min_df}")
        print("=" * 50)

        vectorizer = create_tfidf_vectorizer(
            ngram_range=(1, 2),
            min_df=min_df
        )

        X_train_vectors = vectorizer.fit_transform(X_train)
        X_val_vectors = vectorizer.transform(X_val)

        model = LinearSVC(
            C=1.0,
            random_state=42
        )

        model.fit(X_train_vectors, y_train)

        predictions = model.predict(X_val_vectors)

        print("\nClassification Report:")
        print(classification_report(
            y_val,
            predictions,
            target_names=CLASS_NAMES
        ))

        print("Accuracy:", accuracy_score(y_val, predictions))
        print("Macro F1:", f1_score(
            y_val, predictions, average="macro"
        ))
        print("Weighted F1:", f1_score(
            y_val, predictions, average="weighted"
        ))

        cm = confusion_matrix(y_val, predictions)

        display = ConfusionMatrixDisplay(
            confusion_matrix=cm,
            display_labels=CLASS_NAMES
        )

        display.plot(xticks_rotation=45, cmap="Blues")
        plt.tight_layout()

        plt.savefig(
            f"reports/figures/confusion_matrix_{experiment_name}.png",
            dpi=300,
            bbox_inches="tight"
        )

        plt.close()


if __name__ == "__main__":
    main()