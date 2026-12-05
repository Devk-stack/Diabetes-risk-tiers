# Diabetes risk stratification: where to focus outreach

> **[Open the live dashboard](https://devk-stack.github.io/Diabetes-risk-tiers/dashboard.html)** · [Excel models](excel/) · [Charts](charts/)

![Key chart](charts/01_risk_tiers.png)


## The answer
**A cross-validated model (AUC 0.84) lets a care team reach 59% of diabetic patients by contacting the top 30% by risk, versus 30% with random contact.**

## Charts

![01 risk tiers](charts/01_risk_tiers.png)

![02 capture curve](charts/02_capture_curve.png)

![03 drivers](charts/03_drivers.png)

_Interactive dashboard: download `dashboard.html` and open it in any browser (GitHub shows HTML files as code, not as a page)._

## What we found
1. **The top risk tier has 73% prevalence**, 2.1x the 35% average; the bottom tier has 3%.
2. **A single measurement already ranks well:** glucose alone gives AUC 0.79; the model adds a little (0.84).
3. **Glucose is the main driver**, followed by bmi and pregnancies (permutation importance on held-out patients).
4. **Data quality matters:** several fields record 0 for missing (insulin missing for 374 of 768 patients), handled as missing.

## What we recommend
- Prioritise outreach by risk tier.
- Screen first on glucose and BMI.
- Validate on the health system's own population before deployment.

> **[Open the live dashboard](https://devk-stack.github.io/Diabetes-risk-tiers/dashboard.html)** · [Excel models](excel/) · [Charts](charts/)

![Key chart](charts/01_risk_tiers.png)

> **Data note:** 768 women of Pima Indian heritage; results do not transfer to other populations without validation. Research dataset, not a clinical tool.

## How we got there
1. Treat impossible zeros as missing.
2. Score patients with 5-fold cross-validation (logistic regression vs gradient boosting).
3. Group by predicted risk into four tiers and compute targeting value with SQL (DuckDB).
4. Explain drivers with permutation importance (see `ML_EXPLAINED.md`).

**Data:** Pima Indians Diabetes dataset (NIDDK via UCI/Kaggle); 768 patients, 8 measurements

## What is in this folder
| File | Purpose |
|---|---|
| `analysis.py` | Pipeline |
| `queries.sql` | SQL summaries |
| `ML_EXPLAINED.md` | Plain-English guide + interview Q&A |
| `dashboard.html` | Interactive dashboard |
| `charts/` | Three charts |
| `excel/` | Formula dashboard + native PivotTables |
| `data/` | Outputs |

## Reproduce
```bash
pip install pandas scikit-learn matplotlib plotly xlsxwriter duckdb
python analysis.py
```
