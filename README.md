# Indonesia Food Inflation: Data Pipeline, Nowcasting Model & Dashboard

An end-to-end project that integrates 27 scattered official datasets into one modeling dataset, nowcasts monthly food inflation in Indonesia with machine learning, and exposes the results in an interactive Streamlit dashboard.

**Live demo:** https://indonesia-food-inflation-prediction-ai-6qu4m64r7cvecw5x5vqhky.streamlit.app/
_(The free-tier app may take about 30 seconds to wake up on the first visit.)_

---

## Problem

There is no ready-to-use dataset for modeling food inflation in Indonesia. The relevant data is spread across several official sources, in different formats and not aligned in time:

- **BPS** (Statistics Indonesia): inflation
- **Bank Indonesia**: commodity prices
- **BMKG**: rainfall

In total, 27 raw datasets covering 2020-2025 had to be cleaned and integrated before any modeling was possible.

## Approach

### 1. ETL pipeline
- **Extract:** collect inflation, commodity price (rice, chili, meat, egg), restaurant inflation and rainfall data from the three sources
- **Transform:** merge multi-year files, standardize date formats, handle missing values, align everything to a monthly index
- **Feature engineering:** month-over-month price changes (%), rainfall anomaly, lagged inflation (t-1, t-2)
- **Load:** a single master dataset (`dataset/final_dataset.csv`)

### 2. Modeling
Task: **nowcasting**. Prices and rainfall of month *t* are used to estimate inflation of month *t*. This is not a forecast of next month's inflation.

Models: Ridge Regression and XGBoost Regressor (shallow trees and subsampling, because the dataset is small). Final feature set: 14 features.

### 3. Dashboard
A Streamlit app with inflation trends, the relationship between chili price changes and inflation, model feature importance, and a chili price sensitivity simulation.

## Validation

Time-series data requires time-aware validation. A random split would let the model see the future.

**Walk-forward validation:** 6 expanding-window folds, each testing on 3 consecutive months (roughly Jul 2024 - Dec 2025). Metric: MAE of monthly inflation (percentage points).

| Model | Mean MAE | Std across folds |
|---|---|---|
| Naive (last month's inflation) | 0.929 | 0.34 |
| Ridge | 0.760 | 0.44 |
| Ridge (standardized features) | 0.768 | 0.39 |
| **XGBoost** | **0.734** | **0.22** |

Per-fold MAE:

| Model | F1 | F2 | F3 | F4 | F5 | F6 |
|---|---|---|---|---|---|---|
| Naive | 0.49 | 0.58 | 1.37 | 1.38 | 0.91 | 0.85 |
| Ridge | 0.49 | 0.47 | 1.01 | 1.62 | 0.66 | 0.32 |
| Ridge (scaled) | 0.50 | 0.46 | 1.02 | 1.52 | 0.62 | 0.48 |
| XGBoost | 0.59 | 0.48 | 1.09 | 0.88 | 0.85 | 0.52 |

**How to read this**
- All three models improve on the naive baseline by roughly 17-21% on average.
- The differences **among** the three models are within fold-to-fold noise and should not be treated as a ranking.
- XGBoost was the most stable (lowest variation) and beat the naive baseline in 5 of 6 folds. Ridge had its largest error in one of the most volatile folds (fold 4: 1.62, worse than naive), which is consistent with linear models extrapolating poorly during price shocks.
- With about 68 monthly observations, these results are indicative, not conclusive.

### Data leakage found and fixed

An earlier version of this project reported an almost perfect Ridge result (R² = 0.998 on a 3-month test set). That result was caused by target leakage: the engineered features `inflation_momentum` and the rolling means of inflation included the **current month's** inflation, so the model could reconstruct the target from its own inputs. These features were removed, the first rows (whose lags were back-filled) were dropped, and all models were re-evaluated with walk-forward validation against a naive baseline. The numbers above are the corrected ones.

## Findings

In the XGBoost model, the largest feature importances belong to the **percentage price changes** of chili, meat and rice, while the chili price **level** ranks much lower. This suggests that month-to-month price movements carry more signal than absolute prices.

Caveats: importance comes from a small training set and can change with data or seed; it describes the model, not a causal effect.

## Dashboard

- KPI summary and yearly inflation trend
- Scatter plot of chili price change vs. inflation (hover to identify months)
- Top-10 feature importance
- **Sensitivity simulation:** change chili prices by -50% to +100% and see the model's predicted inflation, holding other variables at last month's values. The simulated price level and percentage change are adjusted together so the input stays consistent. This is a sensitivity analysis of the model, not a causal estimate, and tree-based models do not extrapolate beyond the training range.

## Limitations

- Small dataset (about 68 monthly observations), so estimates are noisy.
- Nowcasting only: it needs same-month prices and does not predict future inflation.
- `lag_inflation` and `lag_1` are identical columns (redundant feature).
- Non-food drivers (policy changes, subsidies, exchange rate, global prices) are not modeled.
- No hyperparameter search; settings were chosen conservatively because of the data size.

## How to run locally

```bash
git clone https://github.com/athadhana-hash/Indonesia-Food-Inflation-Prediction-AI.git
cd Indonesia-Food-Inflation-Prediction-AI
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

# 1. Build the dataset
python data_preprocessing/build_main_dataset.py

# 2. Preprocess, then train (saves model/xgb_model.pkl)
jupyter notebook data_preprocessing/process.ipynb
jupyter notebook train_model/model.ipynb

# 3. Launch the dashboard (run from the repository root)
streamlit run dashboard/dashboard.py
```

## Project structure

```
dataset/             raw and final datasets
data_preprocessing/  ETL scripts and preprocessing notebook
EDA/                 exploratory analysis
train_model/         model training and validation (model.ipynb)
model/               saved model (xgb_model.pkl)
dashboard/           Streamlit app
```

## Tech stack

Python, Pandas, NumPy, scikit-learn, XGBoost, Altair, Streamlit, Jupyter

## Author

Muhammad Atha Ramadhana, Computer Engineering, Universitas Syiah Kuala
[LinkedIn](https://linkedin.com/in/muhammad-atha-ramadhana-52771a388) · [GitHub](https://github.com/athadhana-hash)
