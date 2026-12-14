# Medical Cost Prediction – Insurance Dataset

Exploratory analysis and machine learning models to explain and predict individual medical costs of health insurance beneficiaries.

Group project for **Programming Fundamentals**, MSc in Data Science, ISCTE – University Institute of Lisbon (2026/27).
Authors: João Martins, Martim Batista, Sofia Pascoalinho.

> The notebook is written in Portuguese. This README gives an English summary.

## Problem

Which beneficiary characteristics are linked to higher annual medical costs, and how accurately can those costs be predicted?

- **Q1.** Which characteristics are associated with higher costs?
- **Q2.** What is the impact of smoking, and how does it combine with obesity?
- **Q3.** Are there cost differences between regions or sexes?
- **Q4.** Can we predict an individual's medical costs? (supervised regression)

## Data

`Insurance.csv`: 1,520 records, 7 variables (age, sex, BMI, children, smoker, region, charges).
The target variable is `charges`, in USD.

## Approach

Follows the **CRISP-DM** methodology:

1. Data understanding: variable types, missing values, duplicates, inconsistent categories
2. Data preparation and cleaning with **pandas**
3. Visualisation with **matplotlib**
4. Modelling with **scikit-learn**: linear regression, linear regression with interactions, decision tree, Random Forest, and a mean baseline
5. Evaluation on a hold-out test set and with cross-validation (MAE, RMSE, R²)

## Key findings

- **Smokers** have average costs about **3.8× higher** than non-smokers (USD 32,007 vs 8,466).
- **Smoking + obesity** is the most expensive combination: among smokers, average costs almost double when BMI ≥ 30 (USD 21,436 → 41,309).
- **Age** is the second most important factor; region and sex show only small differences.

## Model results (test set)

| Model | MAE (USD) | RMSE (USD) | R² |
|---|---|---|---|
| **Random Forest** | **2,293** | **4,146** | **0.89** |
| Linear regression with interactions | 2,383 | 4,227 | 0.89 |
| Decision tree | 2,597 | 4,275 | 0.88 |
| Linear regression | 4,085 | 5,770 | 0.79 |
| Mean baseline | 9,378 | 12,547 | 0.00 |

With cross-validation, the best models reach an average **R² of 0.85**.

## How to run

```bash
pip install -r requirements.txt
jupyter notebook insurance_analysis.ipynb
```

Keep `Insurance.csv` in the same folder as the notebook.
