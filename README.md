# LoanTap-Personal-Loan-Default-Risk-Credit-Decisioning


An end-to-end credit risk classification and threshold-optimization workflow for predicting personal loan defaults, built to balance high default recall against credit-risk decisioning trade-offs.

---

## Problem Statement & Business Context

In consumer lending, missing actual defaulters (**false negatives**) exposes the lender to direct principal loss, whereas flagging creditworthy borrowers as risky (**false positives**) reduces approval volume and interest income.

This project builds a leakage-free binary classification pipeline to identify high-risk loans, compares linear, bagging, and gradient-boosted architectures, and tunes the probability cutoff to achieve **85%–90% default recall** while framing precision trade-offs around practical lending policies (multi-band review/decline routing, risk-based pricing, and expected-loss thresholding).

---

## Dataset & Split Design

* **Domain & Features:** Personal loan origination and repayment attributes including borrower income, loan amount, interest rate, debt-to-income ratio (`DTI`), loan grade, and credit-history indicators.
* **Leakage-Free Preprocessing:**
  * Stratified train / validation / test split (`60%` train / `20%` validation / `20%` held-out test, with `train_test_split(..., stratify=y)`).
  * Clean string normalization on categorical fields such as `grade` while preserving missing values (`NaN`).
  * Feature pipeline (`ColumnTransformer` / `Pipeline`) with encoding, median imputation, and feature scaling (`StandardScaler`) **fit exclusively on `X_train`** and applied via `.transform()` to validation and test sets.

---

## Model Benchmarking & Tuning

All models were evaluated using imbalance-aware ranking metrics (`ROC-AUC` and `PR-AUC`) alongside threshold-based `Precision`, `Recall`, and `F1`.

| Model | Split | Threshold | ROC-AUC | PR-AUC | Precision | Recall | F1 |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Baseline Logistic Regression | Validation | 0.50 | 0.7071 | 0.3650 | 0.5200 | 0.0480 | 0.0880 |
| Baseline Random Forest | Validation | 0.50 | 0.7134 | 0.3743 | 0.5500 | 0.0610 | 0.1100 |
| Tuned Random Forest (`balanced`) | Validation | 0.50 | 0.7130 | 0.3735 | 0.3245 | 0.6228 | 0.4267 |
| Baseline XGBoost | Validation | 0.50 | 0.7194 | 0.3822 | 0.5602 | 0.0671 | 0.1199 |
| Tuned XGBoost (`scale_pos_weight`) | Validation | 0.50 | 0.7196 | 0.3828 | 0.3211 | 0.6622 | 0.4325 |
| **Tuned XGBoost (Final Test)** | **Test** | **0.37** | **0.7175** | **0.3848** | **0.2609** | **0.8514** | **0.3995** |

### Key Modeling Takeaways
* **Gradient boosting leads ranking:** XGBoost outperformed Logistic Regression and Random Forest on both `ROC-AUC` (`0.7196` validation) and `PR-AUC` (`0.3828` validation), capturing non-linear credit-risk interactions more effectively.
* **Default `0.50` cutoffs miss too many defaulters:** Unweighted models at `0.50` had low recall (`0.0480`–`0.0671`). Tuning `XGBClassifier` (`RandomizedSearchCV` with `StratifiedKFold` and `scale_pos_weight`) lifted validation recall to `0.6622` at `0.50`.
* **Threshold sweep to `0.37`:** Lowering the decision threshold from `0.50` down to `0.37` moved recall into the target `85%–90%` band, generalizing cleanly on the held-out test set with **0.8514 recall**, **0.3995 F1**, **0.7175 ROC-AUC**, and **0.3848 PR-AUC**.

---

## Precision–Recall Trade-Off in Credit Decisioning

At a `0.37` threshold (`0.2609` test precision), higher default capture comes with lower precision—meaning some creditworthy applicants cross the risk flag. In production credit risk, teams address this through:

1. **Multi-band decisioning:** Routing borderline scores into **Approve**, **Manual / Automated Review** (income/bank verification), and **Decline** tiers rather than hard-rejecting every flagged applicant.
2. **Risk-based pricing & exposure limits:** Adjusting loan size, tenure, or interest rate/risk premium for elevated-risk applicants where expected return still justifies lending.
3. **Expected-value / loss thresholding:** Weighting false-negative loss against false-positive opportunity cost and portfolio risk appetite.

---

## Repository Structure

```text
├── notebooks/          # EDA, preprocessing, model benchmarking, threshold sweep & test evaluation
├── src/                # Reusable preprocessing and evaluation scripts (optional)
├── reports/            # Benchmark tables, plots, and summary notes
├── README.md
└── requirements.txt
```

---

## Tech Stack

* **Data & Numerical Computing:** Python, Pandas, NumPy
* **Modeling & Tuning:** Scikit-learn, XGBoost
* **Visualization:** Matplotlib, Seaborn
