"""Turn a posting into model inputs: one cleaned text column + a few categorical columns.

Leakage rules:
- seniority words are removed from the title AND the description (labels come from the title,
  and descriptions often repeat it: "We're hiring a Senior ML Engineer...");
- the TF-IDF vocabulary and the one-hot categories are learned on TRAIN rows only
  (build_preprocessor() returns an unfitted transformer; fit it on train, transform the rest).
"""
import re

import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import OneHotEncoder

from .seniority import remove_seniority_terms

# Legal gender markers in EU job titles carry no information about the job:
# (m/w/d), (f/m/d), (x/f/m), H/F, F/H/X, (all genders), (genderneutral)
_GENDER_TAG_RE = re.compile(
    r"\(\s*(?:[mwdfhx]\s*/\s*){1,3}[mwdfhx]\s*\)"
    r"|\b(?:[mwdfhx]\s*/\s*){1,3}[mwdfhx]\b"
    r"|\(?\b(?:all genders|genderneutral)\b\)?",
    flags=re.IGNORECASE,
)

# First words of company names that are too generic to strip from the whole text
_GENERIC_FIRST_WORDS = {
    "the", "data", "digital", "global", "group", "tech", "technology", "solutions", "consulting",
    "bank", "health", "energy", "capital", "software", "systems", "services", "smart", "applied",
}

TEXT_COLUMN = "text"
CATEGORICAL_COLUMNS = ["country", "contract_type", "contract_time"]

def clean_text(text: str | None, keep_seniority_words: bool = False) -> str:
    """Remove gender markers (and, by default, seniority words), then collapse whitespace."""
    text = _GENDER_TAG_RE.sub(" ", text or "")
    if not keep_seniority_words:
        text = remove_seniority_terms(text)
    return re.sub(r"\s+", " ", text).strip()


def mask_company(text: str, company: str | None) -> str:
    """Remove the employer's name, so the model can't simply memorize companies."""
    if not isinstance(company, str) or not company.strip():   # None, NaN or blank
        return text
    names = {company.strip()}
    first_word = company.split()[0]
    if len(first_word) >= 4 and first_word.lower() not in _GENERIC_FIRST_WORDS:
        names.add(first_word)                       # "Apple Inc." → also strip "Apple"
    for name in sorted(names, key=len, reverse=True):
        text = re.sub(rf"(?<!\w){re.escape(name)}(?!\w)", " ", text, flags=re.IGNORECASE)
    return re.sub(r"\s+", " ", text).strip()


def prepare_features(df: pd.DataFrame, mask_companies: bool = False,
                     keep_seniority_words: bool = False, add_location: bool = False) -> pd.DataFrame:
    """Add the model's input columns: one text column + categoricals without missing values.

    keep_seniority_words: only for the SALARY task. Seniority labels come from the title, so for
    the seniority task these words are leakage; for salary they are a legitimate signal.
    add_location: append the location text (city / region), which matters a lot for pay.
    """
    df = df.copy()
    clean = lambda t: clean_text(t, keep_seniority_words=keep_seniority_words)
    df[TEXT_COLUMN] = df["title"].map(clean) + " | " + df["description"].map(clean)
    if add_location:
        df[TEXT_COLUMN] = df[TEXT_COLUMN] + " | " + df["location"].fillna("")
    if mask_companies:
        df[TEXT_COLUMN] = [mask_company(t, c) for t, c in zip(df[TEXT_COLUMN], df["company"])]
    for col in CATEGORICAL_COLUMNS:
        df[col] = df[col].fillna("unknown")
    return df

def build_preprocessor(max_features: int = 5_000, dense: bool = False) -> ColumnTransformer:
    """Unfitted transformer: TF-IDF on the text + one-hot on the categoricals.
    dense=True returns a normal (non-sparse) matrix, needed by models such as
    HistGradientBoostingClassifier that don't accept sparse input.
    """
    return ColumnTransformer(sparse_threshold=0 if dense else 0.3, transformers=[
        ("text", TfidfVectorizer(
            ngram_range=(1, 2),      # single words and pairs: "machine learning", "computer vision"
            min_df=3,                # a term must appear in at least 3 postings
            max_df=0.9,              # ignore terms that appear almost everywhere
            max_features=max_features,
            sublinear_tf=True,
            strip_accents="unicode",
        ), TEXT_COLUMN),
        ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
    ])