from src.preprocessing import clean_text

def test_lowercase_and_whitespace():
    assert clean_text("  ПРИВЕТ   МИР  ") == "привет мир"

def test_remove_url():
    assert "example.com" not in clean_text("Новость https://example.com")
