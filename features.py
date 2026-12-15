"""Shared feature engineering and schema helpers for demand forecasting."""

from typing import Dict, Iterable, List
import numpy as np
import pandas as pd

CATEGORICAL_COLUMNS: List[str] = [
    "Category",
    "Weather Condition",
    "Seasonality",
    "Region",
    "Store ID",
    "Product ID",
]

NUMERIC_COLUMNS: List[str] = [
    "Price",
    "Discount",
    "Inventory Level",
    "Promotion",
    "Competitor Pricing",
    "Epidemic",
    "Month",
    "Weekday",
    "Discounted_Price",
    "Price_Ratio",
    "Discounted_vs_Comp",
]

FEATURE_COLUMNS: List[str] = CATEGORICAL_COLUMNS + NUMERIC_COLUMNS
TARGET_COLUMN: str = "Demand"


def extract_categories(df: pd.DataFrame, columns: Iterable[str] = CATEGORICAL_COLUMNS) -> Dict[str, List[str]]:
    """Return sorted unique string categories for each categorical column."""
    return {
        col: sorted(df[col].dropna().astype(str).unique().tolist())
        for col in columns
    }


def build_features(
    df: pd.DataFrame,
    categories: Dict[str, List[str]] | None = None,
) -> pd.DataFrame:
    """Create non-leaky model features from raw input records.

    Derives calendar attributes (if Date is present and Month/Weekday are absent),
    pricing interaction terms, and casts categorical columns consistently for
    XGBoost native categorical splitting.
    """
    out = df.copy()

    if "Date" in out.columns and ("Month" not in out.columns or "Weekday" not in out.columns):
        parsed_date = pd.to_datetime(out["Date"], errors="coerce")
        if "Month" not in out.columns:
            out["Month"] = parsed_date.dt.month.fillna(1).astype(int)
        if "Weekday" not in out.columns:
            out["Weekday"] = parsed_date.dt.weekday.fillna(0).astype(int)

    out["Discounted_Price"] = out["Price"] * (1.0 - out["Discount"] / 100.0)
    out["Price_Ratio"] = np.where(
        out["Competitor Pricing"] > 0,
        out["Price"] / out["Competitor Pricing"],
        1.0,
    )
    out["Discounted_vs_Comp"] = out["Discounted_Price"] - out["Competitor Pricing"]

    for col in CATEGORICAL_COLUMNS:
        series = out[col].astype(str)
        if categories and col in categories:
            out[col] = pd.Categorical(series, categories=categories[col])
        else:
            out[col] = series.astype("category")

    for col in NUMERIC_COLUMNS:
        out[col] = pd.to_numeric(out[col], errors="coerce")

    return out[FEATURE_COLUMNS]
