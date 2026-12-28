import pandas as pd

from src.data_loader import load_news_data
from src.preprocessing import prepare_split
from src.vectorization import create_tfidf_vectorizer

from sklearn.svm import LinearSVC


LABELS = {
    0: "спорт",
    1: "происшествия",
    2: "политика",
    3: "наука",
    4: "культура",
    5: "экономика"
}


def main():
    data = load_news_data()

    X_train, y_train = prepare_split(data["train"])
    X_val, y_val = prepare_split(data["validation"])

    vectorizer = create_tfidf_vectorizer()

    X_train_vectors = vectorizer.fit_transform(X_train)
    X_val_vectors = vectorizer.transform(X_val)

    model = LinearSVC(C=1.0, random_state=42)
    model.fit(X_train_vectors, y_train)

    predictions = model.predict(X_val_vectors)

    results = pd.DataFrame({
        "text": X_val,
        "true_label": y_val,
        "predicted_label": predictions
    })

    errors = results[
        results["true_label"] != results["predicted_label"]
    ].copy()

    errors["true_category"] = errors["true_label"].map(LABELS)
    errors["predicted_category"] = errors["predicted_label"].map(LABELS)

    print("Total errors:", len(errors))
    print("\nErrors by true category:")
    print(
        errors["true_category"]
        .value_counts()
        .to_string()
    )

    print("\nErrors for political news:")
    political_errors = errors[
        errors["true_category"] == "политика"
    ]

    politics_as_economics = political_errors[
        political_errors["predicted_category"] == "экономика"
    ]

    print("\nPolitical news predicted as economics:")

    print(
        politics_as_economics[
            ["text", "true_category", "predicted_category"]
        ].head(15).to_string(index=False)
    )
    print(
        political_errors["predicted_category"]
        .value_counts()
        .to_string()
    )
    print("\nExamples of misclassified headlines:")

    print(
        errors[
            ["text", "true_category", "predicted_category"]
        ].head(30).to_string(index=False)
    )


if __name__ == "__main__":
    main()