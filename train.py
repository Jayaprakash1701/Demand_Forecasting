"""Training and benchmarking script for the retail demand forecasting model."""

import argparse
import json
import pickle
import time
from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_absolute_error, r2_score, root_mean_squared_error
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from xgboost import XGBRegressor

from features import (
    CATEGORICAL_COLUMNS,
    FEATURE_COLUMNS,
    NUMERIC_COLUMNS,
    TARGET_COLUMN,
    build_features,
    extract_categories,
)

DATA_PATH = Path("demand_forecasting.csv")
MODEL_JSON_PATH = Path("xgboost_model.json")
MODEL_PATH = Path("xgboost_model.pkl")
METADATA_PATH = Path("model_metadata.json")
ENCODER_PATH = Path("label_encoder.pkl")
METRICS_PATH = Path("model_metrics.json")


def evaluate_predictions(
    model_name: str,
    y_true: pd.Series,
    y_pred: np.ndarray,
    fit_seconds: float = 0.0,
) -> Dict[str, float | str]:
    """Compute uniform regression metrics for a model or baseline."""
    clipped = np.clip(np.asarray(y_pred, dtype=float), 0.0, None)
    non_zero_mask = y_true > 0
    mape = float(
        np.mean(np.abs((y_true[non_zero_mask] - clipped[non_zero_mask]) / y_true[non_zero_mask])) * 100.0
    )
    return {
        "model": model_name,
        "rmse": round(float(root_mean_squared_error(y_true, clipped)), 4),
        "mae": round(float(mean_absolute_error(y_true, clipped)), 4),
        "r2": round(float(r2_score(y_true, clipped)), 4),
        "mape_percent": round(mape, 2),
        "fit_seconds": round(float(fit_seconds), 2),
    }


def compute_seasonal_naive_predictions(
    df: pd.DataFrame,
    split_idx: int,
    lag_days: int = 7,
) -> np.ndarray:
    """Predict each test row using the same (Store ID, Product ID) demand `lag_days` earlier."""
    history = df[["Date", "Store ID", "Product ID", TARGET_COLUMN]].copy()
    history["Target_Date"] = history["Date"] + pd.Timedelta(days=lag_days)
    lookup = history.rename(columns={TARGET_COLUMN: "Lag_Demand"})[
        ["Target_Date", "Store ID", "Product ID", "Lag_Demand"]
    ]

    test_keys = df.iloc[split_idx:][["Date", "Store ID", "Product ID"]].copy()
    merged = test_keys.merge(
        lookup,
        left_on=["Date", "Store ID", "Product ID"],
        right_on=["Target_Date", "Store ID", "Product ID"],
        how="left",
    )
    fallback_mean = float(df.iloc[:split_idx][TARGET_COLUMN].mean())
    return merged["Lag_Demand"].fillna(fallback_mean).to_numpy()


def _fit_and_score_estimator(
    name: str,
    estimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_test: pd.DataFrame,
    y_test: pd.Series,
) -> Dict[str, float | str]:
    """Fit a scikit-learn-compatible estimator and score it on the test split."""
    t0 = time.perf_counter()
    estimator.fit(X_train, y_train)
    elapsed = time.perf_counter() - t0
    preds = estimator.predict(X_test)
    return evaluate_predictions(name, y_test, preds, fit_seconds=elapsed)


def benchmark_models(
    df: pd.DataFrame,
    X_train: pd.DataFrame,
    X_test: pd.DataFrame,
    y_train: pd.Series,
    y_test: pd.Series,
    split_idx: int,
    xgb_model: XGBRegressor,
    xgb_fit_seconds: float,
) -> List[Dict[str, float | str]]:
    """Compare Seasonal Naive, linear, sklearn/optional boosters, and XGBoost."""
    results: List[Dict[str, float | str]] = []

    naive_preds = compute_seasonal_naive_predictions(df, split_idx=split_idx, lag_days=7)
    results.append(evaluate_predictions("Seasonal Naive (7-Day Lag)", y_test, naive_preds, fit_seconds=0.0))

    ridge_prep = ColumnTransformer(
        transformers=[
            ("cat", OneHotEncoder(handle_unknown="ignore"), CATEGORICAL_COLUMNS),
            ("num", StandardScaler(), NUMERIC_COLUMNS),
        ]
    )
    ridge_pipe = Pipeline([("prep", ridge_prep), ("model", Ridge(alpha=1.0))])
    results.append(_fit_and_score_estimator("Ridge Regression (OHE)", ridge_pipe, X_train, y_train, X_test, y_test))

    hgb = HistGradientBoostingRegressor(
        categorical_features="from_dtype",
        max_iter=300,
        max_depth=7,
        learning_rate=0.1,
        random_state=42,
    )
    results.append(_fit_and_score_estimator("HistGradientBoosting (sklearn)", hgb, X_train, y_train, X_test, y_test))

    try:
        from lightgbm import LGBMRegressor

        lgbm = LGBMRegressor(
            n_estimators=400,
            max_depth=7,
            learning_rate=0.1,
            subsample=0.7,
            colsample_bytree=0.9,
            random_state=42,
            n_jobs=-1,
            verbose=-1,
        )
        results.append(_fit_and_score_estimator("LightGBM", lgbm, X_train, y_train, X_test, y_test))
    except ImportError:
        pass

    try:
        from catboost import CatBoostRegressor

        cb_train = X_train.copy()
        cb_test = X_test.copy()
        for col in CATEGORICAL_COLUMNS:
            cb_train[col] = cb_train[col].astype(str)
            cb_test[col] = cb_test[col].astype(str)
        catboost = CatBoostRegressor(
            iterations=400,
            depth=7,
            learning_rate=0.1,
            cat_features=CATEGORICAL_COLUMNS,
            random_seed=42,
            verbose=0,
        )
        results.append(_fit_and_score_estimator("CatBoost", catboost, cb_train, y_train, cb_test, y_test))
    except ImportError:
        pass

    xgb_preds = xgb_model.predict(X_test)
    results.append(evaluate_predictions("XGBoost (Tuned)", y_test, xgb_preds, fit_seconds=xgb_fit_seconds))

    return sorted(results, key=lambda row: float(row["rmse"]))


def train_and_evaluate(
    data_path: Path = DATA_PATH,
    tune_hyperparameters: bool = True,
    run_benchmark: bool = True,
) -> dict:
    """Train XGBRegressor on a chronological 80/20 split, benchmark alternatives, and save artifacts."""
    df = pd.read_csv(data_path)
    df["Date"] = pd.to_datetime(df["Date"])
    df = df.sort_values(["Date", "Store ID", "Product ID"]).reset_index(drop=True)

    categories = extract_categories(df, CATEGORICAL_COLUMNS)
    store_regions = (
        df[["Store ID", "Region"]]
        .drop_duplicates()
        .set_index("Store ID")["Region"]
        .to_dict()
    )

    X = build_features(df, categories=categories)
    y = df[TARGET_COLUMN]

    split_idx = int(len(df) * 0.8)
    X_train, X_test = X.iloc[:split_idx], X.iloc[split_idx:]
    y_train, y_test = y.iloc[:split_idx], y.iloc[split_idx:]

    base_model = XGBRegressor(
        objective="reg:squarederror",
        enable_categorical=True,
        random_state=42,
        n_jobs=-1,
    )

    t0 = time.perf_counter()
    if tune_hyperparameters:
        param_dist = {
            "n_estimators": [200, 300, 400],
            "max_depth": [5, 6, 7],
            "learning_rate": [0.05, 0.1],
            "subsample": [0.7, 0.8, 0.9],
            "colsample_bytree": [0.7, 0.8, 0.9],
            "min_child_weight": [3, 5, 7],
        }
        search = RandomizedSearchCV(
            estimator=base_model,
            param_distributions=param_dist,
            n_iter=10,
            scoring="neg_root_mean_squared_error",
            cv=TimeSeriesSplit(n_splits=3),
            random_state=42,
            verbose=1,
            n_jobs=1,
        )
        search.fit(X_train, y_train)
        best_model = search.best_estimator_
        best_params = search.best_params_
    else:
        best_params = {
            "n_estimators": 400,
            "max_depth": 7,
            "learning_rate": 0.1,
            "subsample": 0.7,
            "colsample_bytree": 0.9,
            "min_child_weight": 3,
        }
        best_model = XGBRegressor(
            objective="reg:squarederror",
            enable_categorical=True,
            random_state=42,
            n_jobs=-1,
            **best_params,
        )
        best_model.fit(X_train, y_train)
    xgb_fit_seconds = time.perf_counter() - t0

    y_pred = best_model.predict(X_test)
    xgb_summary = evaluate_predictions("XGBoost (Tuned)", y_test, y_pred, fit_seconds=xgb_fit_seconds)

    comparison = (
        benchmark_models(
            df=df,
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            split_idx=split_idx,
            xgb_model=best_model,
            xgb_fit_seconds=xgb_fit_seconds,
        )
        if run_benchmark
        else [xgb_summary]
    )

    metrics = {
        "train_rows": int(len(X_train)),
        "test_rows": int(len(X_test)),
        "train_date_range": [str(df["Date"].iloc[0].date()), str(df["Date"].iloc[split_idx - 1].date())],
        "test_date_range": [str(df["Date"].iloc[split_idx].date()), str(df["Date"].iloc[-1].date())],
        "rmse": xgb_summary["rmse"],
        "mae": xgb_summary["mae"],
        "r2": xgb_summary["r2"],
        "mape_percent": xgb_summary["mape_percent"],
        "best_params": best_params,
        "feature_importances": {
            feat: round(float(imp), 4)
            for feat, imp in sorted(
                zip(FEATURE_COLUMNS, best_model.feature_importances_),
                key=lambda item: item[1],
                reverse=True,
            )
        },
        "model_comparison": comparison,
    }

    best_model.save_model(MODEL_JSON_PATH)
    with open(MODEL_PATH, "wb") as f:
        pickle.dump(best_model, f)

    encoder_metadata = {
        "categories": categories,
        "store_regions": store_regions,
        "feature_columns": FEATURE_COLUMNS,
    }
    with open(METADATA_PATH, "w", encoding="utf-8") as f:
        json.dump(encoder_metadata, f, indent=2)
    with open(ENCODER_PATH, "wb") as f:
        pickle.dump(encoder_metadata, f)

    with open(METRICS_PATH, "w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)

    return metrics


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train and benchmark demand forecasting models.")
    parser.add_argument("--data-path", type=Path, default=DATA_PATH, help="Path to demand CSV dataset.")
    parser.add_argument("--no-tune", action="store_true", help="Skip RandomizedSearchCV and fit best-known params.")
    parser.add_argument("--skip-benchmark", action="store_true", help="Skip baseline and alternative model benchmark.")
    return parser.parse_args()


if __name__ == "__main__":
    args = _parse_args()
    results = train_and_evaluate(
        data_path=args.data_path,
        tune_hyperparameters=not args.no_tune,
        run_benchmark=not args.skip_benchmark,
    )
    print(json.dumps(results, indent=2))
