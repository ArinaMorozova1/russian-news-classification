# Russian News Classification

Russian-language NLP project for classifying news headlines into topic categories.

## Planned workflow
1. Inspect the dataset and its schema.
2. Analyze class distribution and text quality.
3. Build a preprocessing pipeline.
4. Train TF-IDF baselines: Multinomial Naive Bayes, Logistic Regression, and Linear SVM.
5. Compare precision, recall, F1-score, and confusion matrices.
6. Save the best model and add a prediction interface.

## Dataset
Designed for `ai-forever/headline-classification`:
https://huggingface.co/datasets/ai-forever/headline-classification

The dataset is not included in this repository; the inspection script downloads it.
Verify the dataset card and current license/terms before publishing.

## Setup
```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python -m src.inspect_data
```

## Status
Initial scaffold only. No model has been trained and no performance results are claimed.
