"""Turn the clean postings into a modelling dataset: market, train/cv/test split, salary bands.

Order matters: we split FIRST, then learn the band thresholds from the training rows only,
so nothing about the cv/test salaries leaks into how the labels are defined.
"""
import pandas as pd
from sklearn.model_selection import train_test_split

from .clean import CLEAN_PATH
from .config import PROJECT_ROOT
from .seniority import seniority_from_title

DATASET_PATH = PROJECT_ROOT / "data" / "dataset.parquet"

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


def assign_split(df: pd.DataFrame, cv_size: float = 0.2, test_size: float = 0.2,
                 seed: int = SEED) -> pd.DataFrame:
    """60/20/20 train/cv/test, stratified by market and by whether a salary is available."""
    df = df.copy()
    strata = df["market"] + "_" + df["salary_annual"].notna().astype(str)
    train_idx, rest_idx = train_test_split(
        df.index, test_size=cv_size + test_size, stratify=strata, random_state=seed)
    cv_idx, test_idx = train_test_split(
        rest_idx, test_size=test_size / (cv_size + test_size),
        stratify=strata.loc[rest_idx], random_state=seed)
    df["split"] = "train"
    df.loc[cv_idx, "split"] = "cv"
    df.loc[test_idx, "split"] = "test"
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