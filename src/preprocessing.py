import re


def clean_text(text: str) -> str:
    if not isinstance(text, str):
        return ""

    text = text.lower()

    # Remove Markdown links
    text = re.sub(r"\[([^\]]*)\]\(https?://[^)]+\)", r"\1", text)

    # Remove URLs
    text = re.sub(r"https?://\S+|www\.\S+", " ", text)

    # Normalize all Unicode whitespace
    text = re.sub(r"\s+", " ", text)

    return text.strip()


def clean_texts(texts: list[str]) -> list[str]:
    return [clean_text(text) for text in texts]


def prepare_split(
    dataframe,
    text_column: str = "text",
    label_column: str = "label"
) -> tuple[list[str], list[int]]:
    texts = clean_texts(dataframe[text_column].tolist())
    labels = dataframe[label_column].tolist()

    return texts, labels
