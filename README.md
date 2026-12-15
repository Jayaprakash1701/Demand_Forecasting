# Retail Demand Forecasting

A machine learning project for predicting daily retail product demand across stores and catching inventory shortfalls before they turn into stockouts.

I started with a simple 6-feature XGBoost model inside a notebook, then expanded it into a proper training pipeline and a Streamlit app after seeing how much signal was left unused in the dataset.

---

## The Problem

Retail teams have to balance two costly mistakes every day: ordering too little (stockouts and lost sales) or ordering too much (tied-up cash and storage costs). Demand in this dataset shifts sharply with promotions, price cuts, competitor pricing, weather, seasonality, and epidemic disruptions—so simple rules of thumb like "use last week's numbers" miss by a wide margin.

---

## Dataset

The data lives in `demand_forecasting.csv` and covers **76,000 daily records** from **January 1, 2022 to January 30, 2024** (760 days):

* **5 stores** (`S001`–`S005`) across **4 regions** (`North`, `South`, `East`, `West`)
* **20 products** (`P0001`–`P0020`) across **5 categories** (`Clothing`, `Electronics`, `Furniture`, `Groceries`, `Toys`)
* Pricing (`Price`, `Discount`, `Competitor Pricing`), `Inventory Level`, `Promotion`, `Weather Condition`, `Seasonality`, `Epidemic`, and the target `Demand`

There are no missing values or duplicate rows in the raw file.

---

## What Changed From EDA to the Final Model

In `main.ipynb`, exploratory analysis made a few things clear:

1. **Context matters more than list price alone.** Promotions raise average demand from `95.0` to `123.3` units, while epidemic periods drop it from `112.9` to `70.2`. Weather (`Sunny` vs. `Snowy`/`Rainy`) and category differences (`Groceries` vs. `Furniture`) also drive big swings.
2. **Avoid target leakage.** Columns like `Units Sold`, `Units Ordered`, and `Sell_Through_Rate` correlate strongly with demand only because they happen alongside or after demand is realized, so they are intentionally excluded from model features.
3. **Evaluate on future dates, not a random shuffle.** Instead of a random 80/20 split, `train.py` sorts records chronologically, trains on `2022-01-01` to `2023-08-31` (60,800 rows), and tests on `2023-09-01` to `2024-01-30` (15,200 rows) using `TimeSeriesSplit` for cross-validation.
4. **Keep training and serving identical.** `features.py` holds the shared feature builder (`Discounted_Price`, `Price_Ratio`, `Discounted_vs_Comp`, `Month`, `Weekday`, and categorical dtypes) so the Streamlit app transforms inputs the exact same way as `train.py`.

Moving from the original 6-feature random-split model (`R² = 0.4229`, `RMSE = 35.70`) to this 17-feature pipeline with XGBoost's native categorical support brought test `R²` up to **0.9701** and cut `RMSE` to **7.62 units**.

---

## Model Benchmark

All models below were evaluated on the same chronological test window (`2023-09-01` to `2024-01-30`, 15,200 rows):

| Model | RMSE | MAE | R² | MAPE | Fit Time |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **XGBoost (Tuned)** | **7.6212** | **5.0342** | **0.9701** | **7.95%** | 1.78s |
| HistGradientBoosting (sklearn) | 12.8838 | 8.5957 | 0.9146 | 13.38% | 2.87s |
| Ridge Regression (One-Hot) | 33.0695 | 25.6672 | 0.4373 | 37.69% | 0.16s |
| Seasonal Naive (7-Day Lag) | 54.7196 | 42.7386 | -0.5405 | 59.32% | 0.00s |

Compared to repeating the same store/product's demand from 7 days earlier, XGBoost reduces RMSE by **86.1%**. (`train.py` will also include LightGBM and CatBoost automatically in the benchmark if they are installed.)

---

## Files in This Repo

* `app.py` — Streamlit UI with three tabs:
  * **Single Item Forecast**: Enter store, product, date, pricing, inventory, and external conditions to get a demand prediction, discounted price vs. competitor comparison, and a stockout/reorder alert.
  * **Batch CSV Forecast**: Upload a CSV of scenarios and download predictions with `Suggested_Reorder` quantities.
  * **Model Benchmark**: View test metrics, top feature drivers, and the model comparison table.
* `features.py` — Shared feature engineering and schema definitions.
* `train.py` — Trains XGBoost, runs the baseline/model benchmark, and saves portable JSON artifacts (`xgboost_model.json`, `model_metadata.json`, `model_metrics.json`) along with `.pkl` backups.
* `main.ipynb` — Data exploration, plots, and summary checks.
* `machine_learning.ipynb` — Notebook wrapper that runs the training pipeline and plots feature importances.
* `requirements.txt` — Python package list.

---

## Running Locally

Install dependencies:

```bash
pip install -r requirements.txt
```

Start the Streamlit app:

```bash
streamlit run app.py
```

Retrain and run the benchmark:

```bash
# With RandomizedSearchCV tuning
python train.py

# Faster run using the tuned hyperparameters directly
python train.py --no-tune
```
