# The machine-learning part, in plain English

## The question
Given routine measurements (glucose, BMI, age, pregnancies, blood pressure, family-history score), who is most likely to have diabetes, so a care-management team can reach them first?

## The models
- **Logistic regression**: a weighted score turned into a probability. Simple and explainable.
- **Gradient boosting**: many small decision trees, each fixing the last one's errors; handles missing values natively.
Several measurements are recorded as 0 when missing (e.g. insulin); we treat those as **missing**, not as real zeros.

## How it is tested
**5-fold cross-validation** gives every patient a risk score from a model that never saw them. **AUC** measures ranking quality (0.5 coin flip, 1.0 perfect).

## From score to action: risk tiers
Patients are ranked by predicted risk and grouped into four equal tiers (Low to Very high). The business question is **targeting**: if we can only call the top 30%, what share of diabetic patients do we reach? A **lift** of 2x means the target group has twice the prevalence of the population.

## What drives risk? (permutation importance)
Shuffle one measurement on held-out patients and see how much accuracy drops. Big drop = important.

## Questions and limits
**Why not accuracy?** Classes are imbalanced (35% positive); ranking and capture are more useful.
**How did you treat missing data?** Zeros in physiological fields are impossible, so treated as missing; boosting handles them, logistic uses median imputation.
**Limits?** 768 women of Pima heritage; results do not transfer to other populations without validation.
