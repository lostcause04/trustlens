import re
from typing import List

try:
    import nltk
    from nltk.stem import WordNetLemmatizer
    _nltk_available = True
except Exception:
    _nltk_available = False
    WordNetLemmatizer = None  # type: ignore


_url_re = re.compile(r"https?://\S+|www\.\S+")
_email_re = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
_non_alpha_re = re.compile(r"[^a-z\s]")
_multi_space_re = re.compile(r"\s+")


def basic_clean(text: str) -> str:
    if not isinstance(text, str):
        return ""
    text = text.lower()
    text = _url_re.sub(" ", text)
    text = _email_re.sub(" ", text)
    text = _non_alpha_re.sub(" ", text)
    text = _multi_space_re.sub(" ", text)
    return text.strip()


def maybe_lemmatize(tokens: List[str]) -> List[str]:
    if not _nltk_available:
        return tokens
    try:
        # Ensure wordnet exists; download once if missing
        nltk.data.find("corpora/wordnet")
    except LookupError:
        nltk.download("wordnet", quiet=True)
        nltk.download("omw-1.4", quiet=True)
    lemmatizer = WordNetLemmatizer()
    return [lemmatizer.lemmatize(t) for t in tokens]


