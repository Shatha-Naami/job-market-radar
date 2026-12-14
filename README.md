# AI Job Market Radar

Predicting the **seniority** and **salary band** of ML/AI job postings in the US and Europe from real, live data, and finding which skills are linked to higher pay.

## Results at a glance

Evaluated **once** on a held-out test set of **companies the model never saw** (company-grouped split).

| Task | Test macro-F1 | Majority baseline | Far errors\* |
| --- | --- | --- | --- |
| Seniority (junior / mid / senior), n = 1,082 | **0.571** | 0.23 | 2% |
| Salary band within market (low / mid / high), n = 204 | **0.520** | 0.17 | 8.8% |

\* *Far error = off by two levels (junior ↔ senior, low ↔ high)*.Salary works for **GB (0.57)** and **EU (0.56)** but **not for the US (0.33, near chance)**: Adzuna estimates 94% of US salaries, leaving only \~180 real US examples.

## Key findings

- **Research roles pay more:** postings mentioning research sit **+49% (EU)** and **+32% (GB)** above their market's median salary.
- **"Hot" GenAI skills are not linked to higher pay:** RAG postings sit **−23% (EU)** and **−18% (GB)** below the median, LLM/GenAI is mixed (+7% EU, −14% GB).
- **Europe hires far more juniors:** 13% of EU postings are junior (internships, *alternance*, *Werkstudent*) vs 5.5% in GB and 2% in the US.
- **Evaluation on unseen companies matters:** a random split overestimated macro-F1 by 0.06–0.08, because the model memorized company boilerplate text.

*Skill premiums are correlations on 1,021 real salaries (median salary vs market median, groups with ≥ 10 postings), not causal effects.*

### Job families (unsupervised, K-means on titles)

K-means (K=8) on TF-IDF job titles found interpretable families without labels (ML Engineer, Data Scientist, AI Engineer, MLOps, Computer Vision, Graduate, ...).

- **ML Engineers out-earn Data Scientists at both levels**: +15 pts at mid, +23 pts at senior (salary vs. market median), so the premium is not just a seniority-mix effect.
- **AI Engineer has the widest spread**: −17% at mid, +32% at senior.
- **Seniority is the strongest driver**: senior medians are 20–50 pts above mid in every family.
- Caveats: \~50 salaries per cell; 47% of titles fell into a generic "mixed" cluster; only \~19% of postings publish a salary (selection bias).

## Data pipeline

| Stage | Postings |
| --- | --- |
| Collected from the Adzuna API (US, GB, DE, NL, FR, AT; 8 queries) | 15,874 |
| Core ML/AI roles (rule-based filter: precision 0.96, recall 0.92 on a 150-title hand-labeled gold set) | 7,222 |
| Unique postings (hidden duplicates removed by content fingerprint) | 5,410 |
| With a real salary (Adzuna estimates excluded) | 1,108 |
| Usable annual salary (monthly figures annualized; day rates and parsing errors dropped) | 1,021 |

## Method

- **Collector:** resumable, idempotent (Adzuna id as primary key + page log), daily API budget as a guardrail, retry with exponential backoff.
- **Labels:** seniority from title keywords (weak labels, 3 languages); salary bands = terciles **within each market** (US, GB, EU) to avoid country confounding, thresholds learned on train only.
- **Leakage controls:** seniority words removed from title and description for the seniority task; company-grouped train/cv/test split; Adzuna-estimated salaries excluded; duplicates removed before splitting.
- **Features:** TF-IDF (1–2 grams) on cleaned title + description, one-hot country and contract fields; for salary also seniority words and location.
- **Models:** logistic regression (α = 0.3, class-balanced). It tied with random forest, HistGradientBoosting and XGBoost on seniority and beat them on salary in company-grouped 5-fold CV, while being 14× faster and interpretable.
- **Neural network check:** small MLPs (1–2 hidden layers, ReLU, early stopping) on the same grouped folds
  scored 0.534–0.543 (seniority) and 0.454–0.505 (salary), below logistic regression, with up to 2× higher
  fold-to-fold variance: too little data for ~320k weights.
## Limitations

- The Adzuna API truncates descriptions to \~500 characters, so many skills are never mentioned.
- 97% of "mid" seniority labels are an assumption (titles without a seniority word).
- Postings with a disclosed salary are not a random sample of the market (selection bias).
- US salary data is too small for a reliable model.

## Project structure

```
src/job_market_radar/
  collect.py     # Adzuna → SQLite (resumable)
  relevance.py   # core ML/AI role filter
  clean.py       # dedupe + salary annualization
  seniority.py   # weak seniority labels + leakage-safe title cleaning
  dataset.py     # markets, company-grouped split, salary bands
  features.py    # TF-IDF + one-hot preprocessing
  train.py       # final models + test evaluation → reports/test_metrics.json
tests/           # 82 unit tests (pytest)
labels/          # hand-labeled relevance gold set
notebooks/       # exploration, experiments, findings
```

## How to run

```bash
uv sync
cp .env.example .env              # add your Adzuna API keys
uv run python -m job_market_radar.collect
uv run python -m job_market_radar.clean
uv run python -m job_market_radar.dataset
uv run python -m job_market_radar.train
uv run pytest
```

## Next steps

- Collect weekly to grow the salary set, especially for the US.
- Unsupervised analysis: job families with K-means, PCA visualization, similar-job search.
- Experiment tracking with MLflow; serving and monitoring in Project 3.
- Replace TF-IDF with sentence embeddings for similar-job search (matches meaning, not words).