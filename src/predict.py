
"""Predict the category of a Russian news headline."""

import joblib

from src.preprocessing import clean_text


MODEL_PATH = "models/news_classifier.joblib"


def main():
    model_bundle = joblib.load(MODEL_PATH)

    pipeline = model_bundle["pipeline"]
    class_names = model_bundle["class_names"]

    print("Russian News Classifier")
    print("Enter a headline or type 'exit' to quit.")

    while True:
        headline = input("\nHeadline: ").strip()

        if headline.lower() == "exit":
            print("Goodbye!")
            break

        if not headline:
            print("Please enter a headline.")
            continue

        cleaned_headline = clean_text(headline)

        prediction = pipeline.predict([cleaned_headline])[0]
        category = class_names[prediction]

        print("Predicted category:", category)


if __name__ == "__main__":
    main()
