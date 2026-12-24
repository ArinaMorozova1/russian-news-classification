"""Load a trained classifier and predict a headline."""
from pathlib import Path
import joblib

MODEL_PATH = Path("models/best_model.joblib")

def predict(text: str):
    if not MODEL_PATH.exists():
        raise FileNotFoundError(f"Model not found: {MODEL_PATH}. Train first.")
    model = joblib.load(MODEL_PATH)
    return model.predict([text])[0]

if __name__ == "__main__":
    headline = input("Enter a Russian news headline: ").strip()
    if headline:
        print("Predicted category:", predict(headline))
