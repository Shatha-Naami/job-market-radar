"""Build the clean dataset: core ML/AI roles only, one row per unique posting."""
import re
import sqlite3

import pandas as pd

from .config import DB_PATH, PROJECT_ROOT
from .relevance import is_core_ml_role

CLEAN_PATH = PROJECT_ROOT / "data" / "jobs_clean.parquet"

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


def build_clean_dataset(raw: pd.DataFrame) -> pd.DataFrame:
    core = raw[raw["title"].map(is_core_ml_role)]
    return deduplicate(core).reset_index(drop=True)


def main() -> None:
    conn = sqlite3.connect(DB_PATH)
    raw = pd.read_sql(f"SELECT {RAW_COLUMNS} FROM jobs", conn)
    conn.close()

    clean = build_clean_dataset(raw)
    clean.to_parquet(CLEAN_PATH, index=False)

    n_core = int(raw["title"].map(is_core_ml_role).sum())
    print(f"raw: {len(raw)} → core: {n_core} → unique core: {len(clean)} "
          f"| with real salary: {int(clean['real_salary'].sum())}")
    print(f"saved → {CLEAN_PATH}")


if __name__ == "__main__":
    main()