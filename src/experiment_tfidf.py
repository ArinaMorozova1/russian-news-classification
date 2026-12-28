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

    print("Train shape:", X_train_vectors.shape)
    print("Validation shape:", X_val_vectors.shape)

    print("Vocabulary size:", len(vectorizer.vocabulary_))
    print("First 20 features:", vectorizer.get_feature_names_out()[:20])


if __name__ == "__main__":
    main()