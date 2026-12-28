"""Text vectorization utilities."""

from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=50_000,
        ngram_range=(1, 2),
        min_df=2,
        sublinear_tf=True
    )