"""Conservative text preprocessing helpers."""
import re

def clean_text(text: str) -> str:
    """Lowercase, remove URLs, and normalize whitespace."""
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = re.sub(r"https?://\\S+|www\\.\\S+", " ", text)
    text = re.sub(r"\\s+", " ", text)
    return text.strip()
