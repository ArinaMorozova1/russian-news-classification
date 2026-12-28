
"""Train and save the final Russian news classifier."""

from pathlib import Path

import joblib
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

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

MODEL_PATH = Path("models/news_classifier.joblib")


def main():
    data = load_news_data()

    # Combine training and validation data.
    import pandas as pd

    train_data = pd.concat(
        [data["train"], data["validation"]],
        ignore_index=True
    )

    X_train, y_train = prepare_split(train_data)

    # Build the final ML pipeline.
    pipeline = Pipeline([
        (
            "tfidf",
            create_tfidf_vectorizer(
                ngram_range=(1, 2),
                min_df=1
            )
        ),
        (
            "classifier",
            LinearSVC(
                C=1.0,
                random_state=42
            )
        )
    ])

    print("Training samples:", len(X_train))
    print("Training final model...")

    pipeline.fit(X_train, y_train)

    # Save the trained pipeline and its configuration.
    MODEL_PATH.parent.mkdir(parents=True, exist_ok=True)

    model_bundle = {
        "pipeline": pipeline,
        "class_names": CLASS_NAMES,
        "config": {
            "model": "LinearSVC",
            "C": 1.0,
            "ngram_range": (1, 2),
            "min_df": 1,
            "max_features": 50_000,
            "sublinear_tf": True
        }
    }

    joblib.dump(model_bundle, MODEL_PATH)

    print("Model saved to:", MODEL_PATH)


if __name__ == "__main__":
    main()
