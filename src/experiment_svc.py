from sklearn.svm import LinearSVC
from sklearn.metrics import accuracy_score, f1_score
from sklearn.metrics import classification_report
from src.data_loader import load_news_data
from src.preprocessing import prepare_split
from src.vectorization import create_tfidf_vectorizer
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

def main():
    data = load_news_data()

    X_train, y_train = prepare_split(data["train"])
    X_val, y_val = prepare_split(data["validation"])

    vectorizer = create_tfidf_vectorizer()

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
         target_names=[
             "спорт",
             "политика",
             "происшествия",
             "культура",
             "экономика",
             "наука"
        ]
    ))
    cm = confusion_matrix(y_val, predictions)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=[
            "спорт",
            "политика",
            "происшествия",
            "культура",
            "экономика",
            "наука"
        ]
    )

    display.plot(xticks_rotation=45, cmap="Blues")
    plt.tight_layout()
    plt.show()

    print("Accuracy:", accuracy_score(y_val, predictions))
    print("Macro F1:", f1_score(y_val, predictions, average="macro"))
    print("Weighted F1:", f1_score(y_val, predictions, average="weighted"))

if __name__ == "__main__":
    main()