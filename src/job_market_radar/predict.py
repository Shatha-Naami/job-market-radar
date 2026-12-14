"""Use the trained models on ONE new job posting (for example, one you found on LinkedIn).

Run:
    uv run python -m job_market_radar.predict --title "Machine Learning Engineer" \
        --country gb --location "London" --description-file job.txt

The models only know what they were trained on, so this script refuses (or warns about)
inputs that are outside that world.
"""
import argparse
import json
from pathlib import Path

import joblib
import pandas as pd

from .config import COUNTRIES
from .dataset import MARKET_BY_COUNTRY, THRESHOLDS_PATH
from .features import prepare_features
from .train import MODELS_DIR, TASKS

# Adzuna gave us at most ~500 characters of each description, so the models never saw more.
# Cutting a full LinkedIn description to the same length avoids training-serving skew.
TRAINED_DESCRIPTION_CHARS = 500


def load_models() -> dict:
    return {task: joblib.load(MODELS_DIR / f"{task}_logreg.joblib") for task in TASKS}


def to_frame(title: str, description: str, country: str, location: str = "",
             contract_type: str | None = None, contract_time: str | None = None) -> pd.DataFrame:
    """One posting in the same shape as the training data."""
    country = country.lower()
    if country not in COUNTRIES:
        raise ValueError(f"country must be one of {COUNTRIES}: the models know nothing about '{country}'")
    return pd.DataFrame([{
        "title": title,
        "description": description[:TRAINED_DESCRIPTION_CHARS],
        "country": country,
        "location": location,
        "company": None,
        "contract_type": contract_type,
        "contract_time": contract_time,
    }])


def predict_posting(posting: pd.DataFrame, models: dict) -> dict:
    """Predicted class + probability of every class, for each task."""
    result = {}
    for task, spec in TASKS.items():
        X = prepare_features(posting, **spec["features"])        # same cleaning as in training
        model = models[task]
        proba = model.predict_proba(X)[0]
        probs = {cls: round(float(p), 2) for cls, p in zip(model.classes_, proba)}
        result[task] = {"prediction": max(probs, key=probs.get), "probabilities": probs}
    return result


def band_ranges(country: str, path: Path = THRESHOLDS_PATH) -> str:
    """The salary band thresholds of the posting's market (learned on the training rows by dataset.py)."""
    market = MARKET_BY_COUNTRY[country.lower()]
    q1, q2 = json.loads(path.read_text())[market]
    return f"{market}: low ≤ {q1:,.0f} < mid ≤ {q2:,.0f} < high (local currency, per year)"

def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--title", required=True)
    parser.add_argument("--country", required=True, help=f"one of {COUNTRIES}")
    parser.add_argument("--location", default="")
    parser.add_argument("--description-file", required=True, type=Path)
    args = parser.parse_args()

    posting = to_frame(args.title, args.description_file.read_text(), args.country, args.location)
    result = predict_posting(posting, load_models())
    for task, r in result.items():
        print(f"{task:9} → {r['prediction']:6}  {r['probabilities']}")
    print(band_ranges(args.country))
    print("\nTest macro-F1 was 0.57 (seniority) and 0.52 (salary band): treat this as a hint, not a fact.")


if __name__ == "__main__":
    main()