# 🏠 Production-Grade Housing Price Prediction Pipeline

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)

An end-to-end predictive modeling pipeline engineered to estimate residential real estate valuations. This project demonstrates statistical data sanitation, ordinal value hierarchy modeling, and a stabilized Ordinary Least Squares (OLS) regression framework optimized for robust generalizability.

---

## 🎯 Executive Summary & Performance

The core objective of this model is to uncover structural pricing drivers and accurately predict property valuations. Rather than optimizing blindly for training accuracy, this pipeline prioritizes **model parsimony and stability**, ensuring clean generalization on unobserved market data.

### Model Evaluation Metrics (Out-of-Sample Test Set)
* **Coefficient of Determination ($R^2$):** `0.6652` *(The model accounts for ~66.5% of total variance in the log-transformed target space)*
* **Log Mean Absolute Error (MAE):** `0.2056`
* **Log Root Mean Squared Error (RMSE):** `0.2542`

> **Analytical Note on Metric Interpretation:** Because the target variable undergoes log-transformation during preprocessing to handle extreme variance, the validation MAE of `0.2056` maps approximately to a real-world average prediction error margin of **~20.5%** across test distributions.

---

## 📈 Strategic Data Insights (EDA)

Exploratory Data Analysis revealed two critical structural properties that directly informed our downstream engineering choices:

### 1. Verification of Ordinal Hierarchy
Multi-variable distribution analysis confirmed a strict, non-nominal progression in market value dictated by property finishing status:
$$\text{Furnished} > \text{Semi-Furnished} > \text{Unfurnished}$$
Treating this feature as a nominal variable (One-Hot Encoding) would discard this natural value gradient. Therefore, a explicit ordinal mapping schema was enforced.

### 2. Variance Stabilization Strategy
Both the target feature (`price`) and the primary continuous feature (`area`) exhibited heavy right-skewness and heteroscedasticity. Left untreated, these violations of OLS assumptions degrade linear coefficients. A mathematical log-transform ($y = \ln(x + 1)$) successfully normalized distributions and stabilized residual variance.

---

## 🛠️ Feature Engineering & Preprocessing Pipeline

To maintain deterministic data integrity, transformations are processed via an isolated, step-by-step pipeline prior to matrix operations:

* **Log-Normalization:** Applied `np.log1p` to `price` and `area` to minimize the leverage of extreme outliers.
* **Ordinal Encoding:** Structured text states into explicit mathematical rankings: 
  ```python
  {'unfurnished': 0, 'semi-furnished': 1, 'furnished': 2}
