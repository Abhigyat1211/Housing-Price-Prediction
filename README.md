# Housing Price Prediction

[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Python 3.8+](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/)

An OLS regression model to estimate residential property prices, with a focus
on getting the preprocessing right rather than chasing accuracy: log-transforms
for skewed variables, and an explicit ordinal encoding for furnishing status
instead of one-hot encoding.

## Results (held-out test set)

| Metric | Value |
|---|---|
| R² | 0.6652 |
| MAE (log space) | 0.2056 |
| RMSE (log space) | 0.2542 |

Since the target is log-transformed during preprocessing, the MAE of 0.2056
roughly corresponds to an average prediction error of **~20.5%** in real
price terms — not the raw MAE number itself, which would be misleading
without that conversion.

## Why log-transform price and area

Both `price` and `area` are heavily right-skewed, which violates the
constant-variance assumption OLS depends on and produces unstable
coefficients if left untreated. Applying `np.log1p` to both brought them
much closer to normal and stabilized residual variance.

## Why furnishing status is ordinal, not one-hot encoded

The data shows a consistent value ordering: `furnished > semi-furnished >
unfurnished`. One-hot encoding would throw that ordering away and force the
model to relearn it from scratch across separate dummy columns. Instead,
furnishing status is mapped directly to an ordinal scale:

```python
{'unfurnished': 0, 'semi-furnished': 1, 'furnished': 2}
```

## What this model doesn't do well (yet)

- **No baseline comparison.** There's no dumb baseline (e.g. mean price, or a
  single-feature regression on area) to show how much the full pipeline is
  actually buying over something trivial.
- **No regularization tried.** A plain OLS fit was used throughout — Ridge or
  Lasso would be a natural next step to check whether any coefficients are
  unstable or whether multicollinearity is an issue.
- **No error analysis.** There's no breakdown of where the model's errors are
  concentrated (e.g. does it do worse on very large or very small properties?)
- **No comparison to a non-linear model.** A tree-based model (Random Forest /
  Gradient Boosting) would likely pick up interaction effects (e.g. area ×
  location) that a linear model structurally can't capture, and would be a
  useful upper-bound comparison even if the final model stays linear.
- **The trained model (`housing_model.pkl`) has no inference script.** Right
  now there's no way to actually load it and get a prediction outside the
  notebook — see "Next steps" below.

## Next steps

1. Add a `predict.py` that loads `housing_model.pkl` and takes raw feature
   values in, so the trained model is actually usable outside the notebook.
2. Add the EDA plots referenced above (skew before/after log-transform,
   residual plots) directly into this README as images, rather than leaving
   them in the notebook only.
3. Try Ridge/Lasso and a single tree-based model as comparisons.
4. Add a basic baseline metric for context (e.g. mean-price baseline R²/MAE).

## Stack

Python, scikit-learn, pandas, numpy, seaborn.

## Repository contents

- `Housing_prediction.ipynb` — full pipeline: EDA, log-transforms, ordinal
  encoding, OLS fit and evaluation.
- `Housing_dataset.csv` — training data.
- `housing_model.pkl` — serialized trained model (see "Next steps" for
  planned inference script).
