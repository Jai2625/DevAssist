"""NLP text preprocessing and dataframe cleaning helpers using NLTK."""

from __future__ import annotations

import re
from functools import lru_cache

import nltk
from nltk.corpus import stopwords
from nltk.stem import WordNetLemmatizer
from nltk.tokenize import word_tokenize

# Preserve negation, comparison, and SQL-relevant directional words
KEEP_WORDS = {
    "no", "not", "never", "without", "none", "zero",
    "from", "by", "between", "above", "below", "over", "under",
    "more", "less", "greater", "lower", "top", "bottom", "most", "least",
    "per", "each", "all", "who", "have", "has", "in", "on", "after", "before",
}


@lru_cache(maxsize=1)
def _get_stopwords() -> set[str]:
    try:
        sw = set(stopwords.words("english"))
    except LookupError:
        sw = {"the", "a", "an", "is", "are", "was", "were", "of", "to", "for", "me", "please", "can", "you"}
    return sw - KEEP_WORDS


@lru_cache(maxsize=1)
def _get_lemmatizer() -> WordNetLemmatizer:
    return WordNetLemmatizer()


def preprocess_nl_text(text: str) -> str:
    """Lowercase, tokenize, lemmatize, and normalize natural language database queries."""
    cleaned = re.sub(r"[^\w\s\-/<>=.]", " ", (text or "").lower()).strip()
    if not cleaned:
        return ""
    try:
        tokens = word_tokenize(cleaned)
    except LookupError:
        tokens = re.findall(r"[a-z0-9_]+", cleaned)

    sw = _get_stopwords()
    lemmatizer = _get_lemmatizer()
    out_tokens: list[str] = []
    for tok in tokens:
        if tok in sw or len(tok) == 0:
            continue
        try:
            lemma = lemmatizer.lemmatize(tok)
        except LookupError:
            lemma = tok
        out_tokens.append(lemma)
    return " ".join(out_tokens)


def normalize_number_words(text: str) -> str:
    """Convert common English number words (one..twenty) into digits for Top-N extraction."""
    mapping = {
        "one": "1", "two": "2", "three": "3", "four": "4", "five": "5",
        "six": "6", "seven": "7", "eight": "8", "nine": "9", "ten": "10",
        "fifteen": "15", "twenty": "20", "fifty": "50", "hundred": "100",
    }
    pattern = re.compile(r"\b(" + "|".join(mapping.keys()) + r")\b", flags=re.IGNORECASE)
    return pattern.sub(lambda m: mapping[m.group(1).lower()], text)

