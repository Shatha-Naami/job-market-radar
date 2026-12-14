"""Turn the clean postings into a modelling dataset: market, train/cv/test split, salary bands.

Order matters: we split FIRST, then learn the band thresholds from the training rows only,
so nothing about the cv/test salaries leaks into how the labels are defined.
"""
import pandas as pd
import json
from sklearn.model_selection import StratifiedGroupKFold
from .clean import CLEAN_PATH
from .config import PROJECT_ROOT
from .seniority import seniority_from_title

DATASET_PATH = PROJECT_ROOT / "data" / "dataset.parquet"
# Small, shareable copy of the band thresholds, so predict.py works without the (private) data
THRESHOLDS_PATH = PROJECT_ROOT / "reports" / "band_thresholds.json"

# Each market has a single currency, so salaries inside a market are directly comparable.
MARKET_BY_COUNTRY = {"us": "US", "gb": "GB", "at": "EU", "de": "EU", "fr": "EU", "nl": "EU"}
BANDS = ["low", "mid", "high"]          # terciles inside each market
SEED = 42


def add_market(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df["market"] = df["country"].map(MARKET_BY_COUNTRY)
    return df


def add_seniority(df: pd.DataFrame) -> pd.DataFrame:
    """Seniority from the title. Unmarked or ambiguous titles default to 'mid' (documented
    assumption); seniority_explicit tells us which labels came from an actual title word."""
    df = df.copy()
    explicit = df["title"].map(seniority_from_title)
    df["seniority_explicit"] = explicit.notna()
    df["seniority"] = explicit.fillna("mid")
    return df


def assign_split(df: pd.DataFrame, seed: int = SEED) -> pd.DataFrame:
    """60/20/20 train/cv/test where every company lands in exactly ONE split.

    Grouping by company means cv/test measure performance on employers the model has never
    seen (a random split let the model memorize companies: CV macro-F1 dropped by 0.06-0.08
    when we evaluated on unseen companies). Folds are also stratified by market and by whether
    a salary is available, so each split keeps the same mix.
    """
    df = df.copy()
    strata = df["market"] + "_" + df["salary_annual"].notna().astype(str)
    groups = df["company"].fillna("unknown").str.strip().str.lower()
    splitter = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=seed)
    folds = [held_out for _, held_out in splitter.split(df, strata, groups)]
    df["split"] = "train"
    df.iloc[folds[0], df.columns.get_loc("split")] = "test"      # 1 fold of 5 = 20%
    df.iloc[folds[1], df.columns.get_loc("split")] = "cv"        # 1 fold of 5 = 20%
    return df


def fit_band_thresholds(train: pd.DataFrame) -> dict[str, tuple[float, float]]:
    """Per market: the 1/3 and 2/3 quantiles of annual salary, learned on TRAIN rows only."""
    thresholds = {}
    for market, g in train.dropna(subset=["salary_annual"]).groupby("market"):
        q1, q2 = g["salary_annual"].quantile([1 / 3, 2 / 3])
        thresholds[market] = (float(q1), float(q2))
    return thresholds


def apply_bands(df: pd.DataFrame, thresholds: dict[str, tuple[float, float]]) -> pd.DataFrame:
    df = df.copy()
    df["salary_band"] = pd.NA
    for market, (q1, q2) in thresholds.items():
        rows = (df["market"] == market) & df["salary_annual"].notna()
        df.loc[rows, "salary_band"] = pd.cut(
            df.loc[rows, "salary_annual"], bins=[-float("inf"), q1, q2, float("inf")],
            labels=BANDS).astype(str)
    return df


def build_dataset(clean: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    df = assign_split(add_seniority(add_market(clean)))
    thresholds = fit_band_thresholds(df[df["split"] == "train"])
    return apply_bands(df, thresholds), thresholds


def main() -> None:
    clean = pd.read_parquet(CLEAN_PATH)
    df, thresholds = build_dataset(clean)
    df.to_parquet(DATASET_PATH, index=False)
    THRESHOLDS_PATH.parent.mkdir(exist_ok=True)
    THRESHOLDS_PATH.write_text(json.dumps(thresholds, indent=2))

    print("Band thresholds (learned on train, local currency):")
    for market, (q1, q2) in thresholds.items():
        print(f"  {market}: low ≤ {q1:,.0f} < mid ≤ {q2:,.0f} < high")
    print("\nRows per split:")
    print(df["split"].value_counts().to_string())
    print("\nSalary bands per market and split:")
    print(pd.crosstab([df["market"], df["salary_band"]], df["split"]).to_string())
    print("\nSeniority per market (explicit = a seniority word was in the title):")
    print(pd.crosstab([df["seniority"], df["seniority_explicit"]], df["market"], margins=True).to_string())
    print(f"\nsaved → {DATASET_PATH}")


if __name__ == "__main__":
    main()