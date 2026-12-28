from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score

from src.data_loader import load_news_data
from src.preprocessing import prepare_split
from src.vectorization import create_tfidf_vectorizer


def main():
    data = load_news_data()

    X_train, y_train = prepare_split(data["train"])
    X_val, y_val = prepare_split(data["validation"])

    vectorizer = create_tfidf_vectorizer()

    X_train_vectors = vectorizer.fit_transform(X_train)
    X_val_vectors = vectorizer.transform(X_val)

    model = LogisticRegression(
        max_iter=1000,
        C=1.0,
        random_state=42
    )

    model.fit(X_train_vectors, y_train)

    predictions = model.predict(X_val_vectors)

    print("Accuracy:", accuracy_score(y_val, predictions))
    print("Macro F1:", f1_score(y_val, predictions, average="macro"))
    print("Weighted F1:", f1_score(y_val, predictions, average="weighted"))


if __name__ == "__main__":
    main()