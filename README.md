# AI Job Market Radar

![tests](https://github.com/Shatha-Naami/job-market-radar/actions/workflows/tests.yml/badge.svg)Predicting the **seniority** and **salary band** of ML/AI job postings in the US and Europe from real, live data, and finding which roles and skills are linked to higher pay. v

## Results at a glance

Evaluated **once** on a held-out test set of **companies the model never saw** (company-grouped split).

| Task | Test macro-F1 | Majority baseline | Far errors\* |
| --- | --- | --- | --- |
| Seniority (junior / mid / senior), n = 1,082 | **0.571** | 0.23 | 2% |
| Salary band within market (low / mid / high), n = 204 | **0.520** | 0.17 | 8.8% |

\* *Far error = off by two levels (junior ↔ senior, low ↔ high).*

Salary works for **GB (0.57)** and **EU (0.56)** but **not for the US (0.33, near chance)**: Adzuna estimates 94% of US salaries, leaving only \~180 real US examples.

## Key findings

- **ML Engineers out-earn Data Scientists at both levels:** +15 points at mid and +23 points at senior level (salary vs. market median), so the gap is not just a seniority-mix effect.
- **Research roles pay more:** postings mentioning research sit **+49% (EU)** and **+32% (GB)** above their market's median salary.
- **"Hot" GenAI skills are not linked to higher pay:** RAG postings sit **−23% (EU)** and **−18% (GB)** below the median; LLM/GenAI is mixed (+7% EU, −14% GB).
- **Europe hires far more juniors:** 13% of EU postings are junior (internships, *alternance*, *Werkstudent*) vs 5.5% in GB and 2% in the US.
- **Evaluation on unseen companies matters:** a random split overestimated macro-F1 by 0.06–0.08, because the model memorized company boilerplate text.

*Salary comparisons are correlations on 1,021 real salaries (median salary vs. market median), not causal effects.*

### Job families (unsupervised)

K-means (K = 8) on TF-IDF job titles, with seniority words removed, found interpretable families without labels: ML Engineer, Data Scientist, AI Engineer, MLOps, Computer Vision, Applied Scientist, Graduate/Consulting, and a generic "mixed" group.

| Family | Mid vs. market median | Senior vs. market median |
| --- | --- | --- |
| ML Engineer | −2.8% | +30.6% |
| AI Engineer | −17.4% | +32.2% |
| Data Scientist | −17.4% | +7.1% |
| Computer Vision | −8.2% | +15.7% |
| MLOps | −5.0% | +14.4% |

Seniority is the strongest driver: senior medians are 20–50 points above mid in every family. Caveats: \~50 salaries per cell; 47% of titles fell into the generic cluster.

## Experiment tracking

Every experiment is logged to **MLflow** (parameters, per-fold scores, models and the git commit), so each number in this README can be traced back to a run.

![Regularization sweep in MLflow](reports/figures/mlflow_lambda_sweep.png)\- **Regularization sweep** (company-grouped 5-fold CV): performance plateaus for α between 0.01 and 0.3 and drops from α = 1 (underfitting). The salary task, with 4× less data, prefers stronger regularization.

- **Neural network check:** small MLPs (1–2 hidden layers, ReLU, early stopping) scored 0.534–0.543 on seniority and 0.454–0.505 on salary, below logistic regression, with up to 2× higher fold-to-fold variance: too little data for \~320k weights.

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
- **Features:** TF-IDF (1–2 grams) on cleaned title + description, one-hot country and contract fields; for salary also seniority words and location. All preprocessing sits inside a scikit-learn `Pipeline`, fitted on training rows only.
- **Models:** logistic regression (α = 0.3, class-balanced). In company-grouped 5-fold CV it tied with random forest, HistGradientBoosting and XGBoost on seniority and beat them on salary, while being 14× faster and interpretable. Small neural networks did not beat it either (see above).

## Limitations

- The Adzuna API truncates descriptions to \~500 characters, so many skills are never mentioned.
- 97% of "mid" seniority labels are an assumption (titles without a seniority word).
- Postings with a disclosed salary are not a random sample of the market (selection bias).
- US salary data is too small for a reliable model.
- The raw data is not included in this repository; reproducing it needs a free Adzuna API key.

## Project structure

```
src/job_market_radar/
  collect.py      # Adzuna → SQLite (resumable)
  relevance.py    # core ML/AI role filter
  clean.py        # dedupe + salary annualization
  seniority.py    # weak seniority labels + leakage-safe title cleaning
  dataset.py      # markets, company-grouped split, salary bands
  features.py     # TF-IDF + one-hot preprocessing
  train.py        # final models + test evaluation → reports/test_metrics.json
  experiments.py  # regularization sweep, logged to MLflow
  neural_net.py   # MLP vs logistic regression, logged to MLflow
  tracking.py     # MLflow setup
tests/            # 88 unit tests (pytest)
labels/           # hand-labeled relevance gold set
notebooks/        # exploration, experiments, findings (01 → 11)
reports/          # test metrics and figures
```

## How to run

```bash
uv sync
cp .env.example .env                              # add your Adzuna API keys
uv run python -m job_market_radar.collect         # API → data/jobs.db
uv run python -m job_market_radar.clean           # → data/jobs_clean.parquet
uv run python -m job_market_radar.dataset         # → data/dataset.parquet
uv run python -m job_market_radar.experiments     # regularization sweep (MLflow)
uv run python -m job_market_radar.neural_net      # neural network comparison (MLflow)
uv run python -m job_market_radar.train           # → models/ + reports/test_metrics.json
uv run pytest

uv run mlflow ui --backend-store-uri sqlite:///mlflow.db   # browse runs at http://127.0.0.1:5000
```

## Use the model on a new job posting

The trained models are attached to the [v1.0 release](https://github.com/Shatha-Naami/job-market-radar/releases/tag/v1.0), so you don't need the data or an API key.

```bash
uv sync
mkdir -p models
# download seniority_logreg.joblib and salary_logreg.joblib from the release into models/
# save the job description as plain text in job.txt
uv run python -m job_market_radar.predict \
    --title "Machine Learning Engineer" --country gb --location "London" \
    --description-file job.txt
```

Example output:

```
seniority → senior  {'junior': 0.05, 'mid': 0.38, 'senior': 0.57}
salary    → high    {'high': 0.61, 'low': 0.12, 'mid': 0.27}
GB: low ≤ 75,667 < mid ≤ 110,000 < high (local currency, per year)
```

**Before you trust the output:**

- Only `us`, `gb`, `de`, `fr`, `nl` and `at` are supported; other countries are refused.
- Descriptions are cut to their first 500 characters, the length the models were trained on.
- The seniority model ignores seniority words in the title on purpose (they were the labels), so it guesses from the description.
- Test macro-F1 is 0.57 (seniority) and 0.52 (salary band), and US salary predictions are near chance: treat the output as a hint.
- `.joblib` files are pickles: only load models from a source you trust. They need the scikit-learn version pinned in `uv.lock`.

## Next steps

- Collect weekly to grow the salary set, especially for the US.
- Replace TF-IDF with sentence embeddings for similar-job search (matches meaning, not words).
- Serve the model behind an API and monitor it on new postings.

## Acknowledgments

Job data from the [Adzuna API](https://developer.adzuna.com/). Built while completing Andrew Ng's Machine Learning Specialization (DeepLearning.AI / Stanford, Coursera