# Russian News Classification

A machine learning project for classifying Russian-language news headlines into six topic categories using TF-IDF and traditional machine learning algorithms.

## Project Overview

The goal is to automatically classify Russian news headlines into one of six categories:

- Sport
- Incidents
- Politics
- Science
- Culture
- Economy

The project covers data inspection, text preprocessing, model comparison, hyperparameter experiments, error analysis, final evaluation, and command-line predictions.

## Dataset

Source: [ai-forever/headline-classification](https://huggingface.co/datasets/ai-forever/headline-classification)

The dataset contains 60,000 headlines:

| Split | Samples |
|---|---:|
| Train | 36,000 |
| Validation | 12,000 |
| Test | 12,000 |
| **Total** | **60,000** |

The dataset is balanced across six classes.

The dataset is downloaded automatically from Hugging Face and is not included in this repository.

## Methodology

### Text Preprocessing

- Convert text to lowercase.
- Remove URLs.
- Preserve link text while removing Markdown link syntax.
- Normalize whitespace.

### Feature Extraction

TF-IDF vectorization with:
- Unigrams and bigrams.
- `min_df=1`.
- `max_features=50,000`.
- Sublinear term frequency scaling.

### Models Compared

The following models were evaluated:

- Multinomial Naive Bayes
- Logistic Regression
- Linear Support Vector Classifier (LinearSVC)

LinearSVC achieved the best validation Macro F1 score among the tested models.

### Hyperparameter Experiments

The project compared:
- Unigrams vs. unigrams and bigrams.
- Different `min_df` values: 1, 2, and 5.

The final configuration was selected using the validation split.

### Evaluation Strategy

The final pipeline was trained on the combined training and validation data (48,000 samples).

The test split (12,000 samples) was used for final evaluation after model selection.

## Results

**Final test performance:**

| Metric | Score |
|---|---:|
| Accuracy | 87.37% |
| Macro F1 | 0.8737 |
| Weighted F1 | 0.8737 |

### F1-score by category

| Category | F1-score |
|---|---:|
| Sport | 0.91 |
| Incidents | 0.88 |
| Politics | 0.84 |
| Science | 0.89 |
| Culture | 0.87 |
| Economy | 0.86 |

### Confusion Matrix

The final confusion matrix is available at:

`reports/figures/confusion_matrix_test.png`

## Error Analysis

An additional error analysis was performed on the validation split.

The analysis identified recurring confusion between Politics and Economy. In particular, 120 of the 282 incorrectly classified political headlines were predicted as Economy.

This suggests that headlines about trade, public finance, economic policy, and government decisions can share similar vocabulary across categories.

A limitation of the TF-IDF approach is that it relies on word and n-gram frequencies rather than understanding semantic context.

## Project Structure

```text
russian-news-classification/
├── src/
│   ├── analyze_errors.py
│   ├── data_loader.py
│   ├── evaluate.py
│   ├── experiment_lr.py
│   ├── experiment_nb.py
│   ├── experiment_svc.py
│   ├── experiment_tfidf.py
│   ├── inspect_data.py
│   ├── predict.py
│   ├── preprocessing.py
│   ├── train.py
│   └── vectorization.py
├── tests/
│   └── test_preprocessing.py
├── reports/
│   └── figures/
│       └── confusion_matrix_test.png
├── models/
├── requirements.txt
└── README.md
```

## Installation

Python 3.12 is used in the development environment.

```bash
git clone https://github.com/ArinaMorozova1/russian-news-classification.git
cd russian-news-classification

python3 -m venv .venv
source .venv/bin/activate

pip install -r requirements.txt
```

## Usage

### Inspect the dataset

```bash
python -m src.inspect_data
```

### Train the final model

```bash
python -m src.train
```

This creates the model artifact at:

`models/news_classifier.joblib`

The trained model is not stored in the repository. Generate it locally before running predictions or evaluation.

### Evaluate the model

```bash
python -m src.evaluate
```

### Predict a headline

```bash
python -m src.predict
```

Enter a Russian news headline. Type `exit` to stop the program.

### Run tests

```bash
python -m pytest -q
```

## Limitations

- The model uses TF-IDF features and does not capture deep semantic relationships.
- Headlines with overlapping political and economic vocabulary can be difficult to distinguish.
- The model is designed for the six categories represented in the training dataset.

## Technologies

Python, pandas, NumPy, scikit-learn, Hugging Face Datasets, Matplotlib, joblib, pytest.