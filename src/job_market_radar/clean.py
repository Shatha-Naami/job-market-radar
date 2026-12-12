"""Build the clean dataset: core ML/AI roles only, one row per unique posting."""
import re
import sqlite3

import pandas as pd

from .config import DB_PATH, PROJECT_ROOT
from .relevance import is_core_ml_role

CLEAN_PATH = PROJECT_ROOT / "data" / "jobs_clean.parquet"
# Plausible range for an annual salary in local currency (decided from the salary EDA)
MIN_ANNUAL = 15_000
MAX_ANNUAL = 450_000

RAW_COLUMNS = ("id, country, query, title, company, location, description, salary_min, "
               "salary_max, salary_is_predicted, contract_type, contract_time, category, created")


def normalize(text) -> str:
    """Lowercase and collapse whitespace, so formatting differences don't hide duplicates."""
    return re.sub(r"\s+", " ", str(text or "")).strip().lower()


def add_dedupe_key(df: pd.DataFrame) -> pd.DataFrame:
    """Fingerprint of a posting: title + company + first 200 chars of the description."""
    df = df.copy()
    df["dedupe_key"] = (
        df["title"].map(normalize) + " | "
        + df["company"].map(normalize) + " | "
        + df["description"].map(normalize).str[:200]
    )
    return df


def deduplicate(df: pd.DataFrame) -> pd.DataFrame:
    """Keep one row per posting, preferring the copy that has a real (non-estimated) salary."""
    df = add_dedupe_key(df)
    df["real_salary"] = df["salary_min"].notna() & (df["salary_is_predicted"] == 0)
    df = df.sort_values(["real_salary", "created"], ascending=[False, True])
    return df.drop_duplicates("dedupe_key", keep="first")

def annualize(amount) -> tuple[float | None, str]:
    """Turn a raw Adzuna salary into an annual figure, or None when it can't be trusted.

    < 1,000      → hourly/daily rates or parsing errors (e.g. "4.0"): dropped
    1,000–10,000 → monthly pay (internship stipends, "per maand" ads): × 12
    ≥ 10,000     → already annual
    The result must then fall inside [MIN_ANNUAL, MAX_ANNUAL], otherwise it is dropped.
    """
    if amount is None or pd.isna(amount):
        return None, "missing"
    if amount < 1_000:
        return None, "dropped_unreliable"
    annual, period = (amount * 12, "monthly") if amount < 10_000 else (float(amount), "annual")
    if not MIN_ANNUAL <= annual <= MAX_ANNUAL:
        return None, "dropped_implausible"
    return annual, period


def add_annual_salary(df: pd.DataFrame) -> pd.DataFrame:
    """Add salary_annual (local currency) and salary_period, for real salaries only."""
    df = df.copy()
    mid = ((df["salary_min"] + df["salary_max"]) / 2).where(df["real_salary"])
    results = mid.map(annualize)
    df["salary_annual"] = [annual for annual, _ in results]
    df["salary_period"] = [period for _, period in results]
    return df


def build_clean_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    core = raw[raw["title"].map(is_core_ml_role)]
    return add_annual_salary(deduplicate(core)).reset_index(drop=True)

def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    raw = pd.read_sql(f"SELECT {RAW_COLUMNS} FROM jobs", conn)
    conn.close()

    clean = build_clean_dataset(raw)
    clean.to_parquet(CLEAN_PATH, index=False)

    n_core = int(raw["title"].map(is_core_ml_role).sum())
    print(f"raw: {len(raw)} → core: {n_core} → unique core: {len(clean)} "
          f"| with real salary: {int(clean['real_salary'].sum())}")
    print("\nsalary_period counts:")
    print(clean["salary_period"].value_counts().to_string())
    print(f"\nusable annual salaries: {int(clean['salary_annual'].notna().sum())}")
    print(f"saved → {CLEAN_PATH}")


if __name__ == "__main__":
    main()