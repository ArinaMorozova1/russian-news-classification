from src.preprocessing import clean_text, clean_texts
import pandas as pd
from src.preprocessing import prepare_split

def test_lowercase_and_whitespace():
    assert clean_text("  ПРИВЕТ   МИР  ") == "привет мир"


def test_remove_url():
    assert "example.com" not in clean_text(
        "Новость https://example.com"
    )


def test_clean_texts():
    texts = ["ПЕРВАЯ НОВОСТЬ", "Вторая   новость"]
    assert clean_texts(texts) == [
        "первая новость",
        "вторая новость"
    ]

def test_prepare_split():
    dataframe = pd.DataFrame({
        "text": ["ПЕРВАЯ НОВОСТЬ", "Вторая   новость"],
        "label": [0, 2]
    })

    texts, labels = prepare_split(dataframe)

    assert texts == ["первая новость", "вторая новость"]
    assert labels == [0, 2]
    assert len(texts) == len(labels)