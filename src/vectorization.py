"""Text vectorization utilities."""

from sklearn.feature_extraction.text import TfidfVectorizer


def create_tfidf_vectorizer(
    ngram_range: tuple[int, int] = (1, 2),
    min_df: int = 2
) -> TfidfVectorizer:
    return TfidfVectorizer(
        max_features=50_000,
        ngram_range=ngram_range,
        min_df=min_df,
        sublinear_tf=True
    )