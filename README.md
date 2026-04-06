# Loan-Default-Risk-Prediction
# Loan Default Prediction — Tree-Based Models

Comparison of Decision Tree, Random Forest, and Gradient Boosting models for predicting loan default and loss amount on a home equity loan dataset.

MSIS — Northwestern University

---

## Dataset

5,960 home equity loan records (HMEQ). Two prediction targets: loan default (binary classification) and loss amount (regression). Preprocessing includes missing value imputation, missing value flag variables, and one-hot encoding for categorical features.

## Results

**Loan Default Classification**

| Model | Accuracy | AUC |
| --- | --- | --- |
| Decision Tree | 0.8876 | 0.82 |
| Random Forest | 0.9153 | 0.96 |
| **Gradient Boosting** | **0.9027** | **0.93** |

**Loss Amount Regression (RMSE)**

| Model | RMSE Train | RMSE Test |
| --- | --- | --- |
| Decision Tree | 4,610 | 5,692 |
| Random Forest | 1,131 | 2,759 |
| **Gradient Boosting** | **1,181** | **2,148** |

## Key Findings

**Most predictive features for loan default:** Debt-to-income ratio (DEBTINC), delinquent credit lines (DELINQ), age of oldest credit line (CLAGE), and derogatory records (DEROG). Higher delinquency, higher debt relative to income, and shorter credit history all increase default risk — consistent with financial intuition.

**Most predictive features for loss amount:** Requested loan amount (LOAN), property value (VALUE), and outstanding mortgage balance (MORTDUE). Higher loan amounts and outstanding balances logically drive higher potential losses.

**Random Forest achieved the highest AUC (0.96)** but Gradient Boosting is the recommended production model — it posted the lowest test RMSE for loss prediction (2,148) and handles outliers more robustly than a single tree or random forest.

## Methods

- Missing value imputation (mode for categorical, median for numeric)
- Missing value flag variables (M_ prefix) to preserve missingness signal
- One-hot encoding for categorical variables
- 80/20 train/test split
- ROC curve and AUC comparison across all three models
- Outlier capping on loss amount (>$50,000)

## Stack

Python, scikit-learn, Pandas, NumPy, Matplotlib, Seaborn

---

*Mary Kate Fitzpatrick — Northwestern University MSIS*
