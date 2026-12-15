"""Streamlit web application for single and batch retail demand forecasting."""

import datetime
import json
import pickle
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from features import build_features

try:
    from xgboost import XGBRegressor
except ModuleNotFoundError:
    XGBRegressor = None

MODEL_JSON_PATH = Path("xgboost_model.json")
MODEL_PATH = Path("xgboost_model.pkl")
METADATA_PATH = Path("model_metadata.json")
ENCODER_PATH = Path("label_encoder.pkl")
METRICS_PATH = Path("model_metrics.json")

st.set_page_config(page_title="Demand Forecasting App", layout="wide")


@st.cache_resource
def load_artifacts():
    """Load trained XGBoost model, category metadata, and evaluation metrics."""
    if XGBRegressor is None:
        raise ModuleNotFoundError(
            f"`xgboost` is not installed in the active Python environment ({sys.executable})."
        )

    if MODEL_JSON_PATH.exists():
        model = XGBRegressor()
        model.load_model(MODEL_JSON_PATH)
    else:
        with open(MODEL_PATH, "rb") as f:
            model = pickle.load(f)

    if METADATA_PATH.exists():
        with open(METADATA_PATH, "r", encoding="utf-8") as f:
            metadata = json.load(f)
    else:
        with open(ENCODER_PATH, "rb") as f:
            metadata = pickle.load(f)

    metrics = {}
    if METRICS_PATH.exists():
        with open(METRICS_PATH, "r", encoding="utf-8") as f:
            metrics = json.load(f)
    return model, metadata, metrics


def season_from_month(month: int) -> str:
    """Map calendar month (1-12) to the dataset's season labels."""
    if month in (12, 1, 2):
        return "Winter"
    if month in (3, 4, 5):
        return "Spring"
    if month in (6, 7, 8):
        return "Summer"
    return "Autumn"


try:
    model, metadata, metrics = load_artifacts()
except ModuleNotFoundError as exc:
    st.error(
        f"{exc}\n\n"
        "Start the app with Python 3.11 (`python -m streamlit run app.py`) "
        "or install dependencies into this interpreter (`pip install -r requirements.txt`)."
    )
    st.stop()
categories = metadata["categories"]
store_regions = metadata.get("store_regions", {})

st.title("Retail Demand Forecasting Application")
st.caption("XGBoost demand forecasting with pricing, inventory, promotion, weather, seasonality, and epidemic signals.")

with st.sidebar:
    st.header("Model Snapshot")
    if metrics:
        st.metric("Test R²", f"{metrics.get('r2', 0):.4f}")
        st.metric("Test RMSE", f"{metrics.get('rmse', 0):.2f} units")
        st.metric("Test MAE", f"{metrics.get('mae', 0):.2f} units")
        st.metric("Test MAPE", f"{metrics.get('mape_percent', 0):.2f}%")
        test_range = metrics.get("test_date_range", [])
        if len(test_range) == 2:
            st.caption(f"Chronological test window: {test_range[0]} to {test_range[1]}")
        top_imp = metrics.get("feature_importances", {})
        if top_imp:
            st.subheader("Top Drivers")
            imp_df = pd.DataFrame(
                list(top_imp.items())[:6],
                columns=["Feature", "Importance"],
            )
            st.bar_chart(imp_df.set_index("Feature"))
    else:
        st.info("Run `python train.py` to generate model evaluation metrics.")

tab_single, tab_batch, tab_bench = st.tabs(
    ["Single Item Forecast", "Batch CSV Forecast", "Model Benchmark"]
)

with tab_single:
    col1, col2, col3 = st.columns(3)

    with col1:
        st.subheader("Store & Product")
        store_id = st.selectbox("Store ID", options=categories["Store ID"])
        default_region = store_regions.get(store_id, categories["Region"][0])
        region_options = categories["Region"]
        region_idx = region_options.index(default_region) if default_region in region_options else 0
        region = st.selectbox("Region", options=region_options, index=region_idx)
        product_id = st.selectbox("Product ID", options=categories["Product ID"])
        category = st.selectbox("Category", options=categories["Category"])

    with col2:
        st.subheader("Pricing & Inventory")
        price = st.number_input("Price ($)", min_value=0.0, value=50.0, step=1.0)
        discount = st.number_input("Discount (%)", min_value=0.0, max_value=100.0, value=10.0, step=1.0)
        competitor_pricing = st.number_input("Competitor Price ($)", min_value=0.0, value=50.0, step=1.0)
        inventory_level = st.number_input("Current Inventory Level", min_value=0, value=100, step=5)

    with col3:
        st.subheader("Calendar & External Context")
        forecast_date = st.date_input("Forecast Date", value=datetime.date(2024, 1, 15))
        default_season = season_from_month(forecast_date.month)
        season_options = categories["Seasonality"]
        season_idx = season_options.index(default_season) if default_season in season_options else 0
        seasonality = st.selectbox("Seasonality", options=season_options, index=season_idx)
        weather = st.selectbox("Weather Condition", options=categories["Weather Condition"])
        promotion_label = st.selectbox("Promotion Active?", options=["No", "Yes"])
        epidemic_label = st.selectbox("Epidemic / Disruption?", options=["No", "Yes"])

    effective_price = price * (1.0 - discount / 100.0)
    price_diff = effective_price - competitor_pricing
    st.divider()
    kpi1, kpi2 = st.columns(2)
    kpi1.metric("Effective Discounted Price", f"${effective_price:.2f}", f"-{discount:.0f}% off list")
    kpi2.metric(
        "Discounted Price vs. Competitor",
        f"${price_diff:+.2f}",
        "Cheaper than competitor" if price_diff < 0 else ("Above competitor" if price_diff > 0 else "At parity"),
    )

    raw_row = pd.DataFrame(
        [
            {
                "Date": forecast_date.isoformat(),
                "Store ID": store_id,
                "Region": region,
                "Product ID": product_id,
                "Category": category,
                "Price": price,
                "Discount": discount,
                "Competitor Pricing": competitor_pricing,
                "Inventory Level": inventory_level,
                "Seasonality": seasonality,
                "Weather Condition": weather,
                "Promotion": 1 if promotion_label == "Yes" else 0,
                "Epidemic": 1 if epidemic_label == "Yes" else 0,
            }
        ]
    )

    if st.button("Predict Demand", type="primary"):
        features_df = build_features(raw_row, categories=categories)
        pred_demand = int(round(max(0.0, float(model.predict(features_df)[0]))))
        gap = inventory_level - pred_demand

        res1, res2, res3 = st.columns(3)
        res1.metric("Predicted Demand", f"{pred_demand} units")
        res2.metric("Current Inventory", f"{inventory_level} units")
        if gap < 0:
            shortfall = abs(gap)
            res3.metric("Inventory Status", f"-{shortfall} units", "Stockout risk", delta_color="inverse")
            st.warning(
                f"Stockout risk: Predicted demand ({pred_demand}) exceeds current inventory ({inventory_level}) "
                f"by **{shortfall} units**. Suggested minimum reorder: **{shortfall} units**."
            )
        else:
            res3.metric("Inventory Buffer", f"+{gap} units", "Sufficient stock")
            st.success(
                f"Inventory is sufficient for predicted demand ({pred_demand} units) with a **{gap}-unit buffer**."
            )

with tab_batch:
    st.subheader("Upload CSV for Batch Forecasting")
    st.write(
        "Upload a CSV containing columns: `Date`, `Store ID`, `Product ID`, `Category`, `Region`, "
        "`Inventory Level`, `Price`, `Discount`, `Weather Condition`, `Promotion`, "
        "`Competitor Pricing`, `Seasonality`, `Epidemic`."
    )
    uploaded_file = st.file_uploader("Choose a CSV file", type=["csv"])
    if uploaded_file is not None:
        batch_df = pd.read_csv(uploaded_file)
        required_cols = {
            "Date",
            "Store ID",
            "Product ID",
            "Category",
            "Region",
            "Inventory Level",
            "Price",
            "Discount",
            "Weather Condition",
            "Promotion",
            "Competitor Pricing",
            "Seasonality",
            "Epidemic",
        }
        missing = sorted(required_cols - set(batch_df.columns))
        if missing:
            st.error(f"Missing required columns: {', '.join(missing)}")
        else:
            batch_features = build_features(batch_df, categories=categories)
            preds = np.round(np.clip(model.predict(batch_features), 0, None)).astype(int)
            out_df = batch_df.copy()
            out_df["Predicted_Demand"] = preds
            out_df["Suggested_Reorder"] = np.maximum(0, out_df["Predicted_Demand"] - out_df["Inventory Level"])

            m1, m2, m3 = st.columns(3)
            m1.metric("Rows Forecasted", f"{len(out_df):,}")
            m2.metric("Total Predicted Demand", f"{int(out_df['Predicted_Demand'].sum()):,} units")
            stockouts = int((out_df["Suggested_Reorder"] > 0).sum())
            m3.metric("Rows at Stockout Risk", f"{stockouts:,}")

            st.dataframe(out_df.head(50), use_container_width=True)
            csv_bytes = out_df.to_csv(index=False).encode("utf-8")
            st.download_button(
                "Download Forecast CSV",
                data=csv_bytes,
                file_name="demand_forecasts.csv",
                mime="text/csv",
            )

with tab_bench:
    st.subheader("Chronological Test Split — Baseline & Model Comparison")
    comparison = metrics.get("model_comparison", [])
    if comparison:
        bench_df = pd.DataFrame(comparison)
        naive_rows = bench_df[bench_df["model"].str.contains("Naive", case=False)]
        if not naive_rows.empty and metrics.get("rmse"):
            naive_rmse = float(naive_rows["rmse"].iloc[0])
            best_rmse = float(bench_df["rmse"].min())
            if naive_rmse > 0:
                improvement_pct = (naive_rmse - best_rmse) / naive_rmse * 100.0
                st.metric(
                    "RMSE Improvement vs. 7-Day Seasonal Naive Baseline",
                    f"{improvement_pct:.1f}% lower error",
                    f"{best_rmse:.2f} vs. {naive_rmse:.2f} units",
                )
        st.dataframe(bench_df, use_container_width=True, hide_index=True)
        st.subheader("RMSE by Model (Lower is Better)")
        st.bar_chart(bench_df.set_index("model")["rmse"])
    else:
        st.info("Run `python train.py` to populate the baseline and model comparison benchmark.")
