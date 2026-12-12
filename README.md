# AI Job Market Radar

Predicting the **salary band** and **seniority level** of ML/AI job postings in the US and Europe, and finding which skills move salaries.

## 1. Project scope

**Question.** Given a job posting (title, description, location, company), can we predict (a) its salary band and (b) its seniority level, and which skills drive higher pay?

**Users.** Job seekers deciding which skills to learn, and anyone comparing the US vs EU ML job markets.

|  | Definition |
| --- | --- |
| **Inputs (x)** | Title (seniority words removed), description text, country/city, company, contract type & time, posting date |
| **Target 1 (y₁)** | Salary band: multiclass, annual salary converted to USD; band thresholds set after EDA |
| **Target 2 (y₂)** | Seniority: junior / mid / senior (lead and above merged into senior) |
| **Data** | Adzuna public job search API: US, UK, DE, NL, FR; ML/AI role keywords; ≥ 5,000 unique postings |
| **Main metric** | Macro-F1 (classes are imbalanced), plus per-class precision/recall and confusion matrix |
| **Baseline** | Majority-class predictor; every model must clearly beat it |

**Known risks**

- Missing salaries, and salaries *estimated by Adzuna* (`salary_is_predicted = 1`): excluded from labels.
- **Label leakage:** seniority labels come from titles, so seniority words are removed from the input features.
- Duplicate postings across job boards; mixed currencies and pay periods (hourly / monthly / yearly).

**Ethics.** Public job-posting data only, no personal data, API terms respected.

## Findings (API exploration)
- Descriptions are truncated to ~500 characters → we use title + snippet (documented limitation).
- Many salaries are **estimated by Adzuna** (`salary_is_predicted = 1`, decimal values, min == max) → excluded from labels.
- Real salary share (first 50 "machine learning engineer" results): US 6%, GB 26%, DE 12%, NL 18%, FR 32% → strong **selection bias**.
- Decision: seniority = primary task (all postings); salary band = secondary task (real salaries only, mainly US/UK); add Austria (salary disclosure required by law).