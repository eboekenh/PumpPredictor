"""Streamlit app for the Pump It Up water pump status classifier.

Run locally with:
    streamlit run streamlit_app.py

Without uploaded data the app runs on a synthetic demo dataset that follows the
Pump It Up schema. Upload the DrivenData CSV files in the sidebar to train and
compare the models on the real data.
"""

from __future__ import annotations

import os
import sys

import numpy as np
import pandas as pd
import streamlit as st
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import LabelEncoder

# Make the src/ layout importable without an editable install.
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), "src"))

from pumpitup.config import RANDOM_SEED, TARGET_COL  # noqa: E402
from pumpitup.data.synthetic import generate_synthetic_pump_data  # noqa: E402
from pumpitup.evaluation.metrics import compute_metrics  # noqa: E402
from pumpitup.features.engineering import (  # noqa: E402
    add_date_features,
    add_geographical_features,
    add_pump_age,
)
from pumpitup.features.preprocess import build_preprocess_pipeline  # noqa: E402
from pumpitup.visualization.plots import (  # noqa: E402
    plot_confusion_matrix,
    plot_target_distribution,
)

STATUS_ORDER = ["functional", "functional needs repair", "non functional"]
STATUS_COLORS = {
    "functional": "#2E9E5B",
    "functional needs repair": "#E0A100",
    "non functional": "#C8463D",
}

# Candidate features. Only the columns present in the loaded data are used.
NUMERIC_CANDIDATES = [
    "amount_tsh",
    "gps_height",
    "longitude",
    "latitude",
    "num_private",
    "population",
    "construction_year",
    "pump_age",
    "distance_from_center",
    "recorded_month",
]
CATEGORICAL_CANDIDATES = [
    "basin",
    "region",
    "extraction_type",
    "extraction_type_class",
    "management",
    "payment_type",
    "water_quality",
    "quantity",
    "source_type",
    "waterpoint_type",
    "pump_age_category",
    "elevation_category",
    "recorded_season",
]
# Categorical columns with more distinct values than this are skipped to keep
# one-hot encoding small enough for a free hosting tier.
MAX_CATEGORIES = 60

st.set_page_config(page_title="PumpPredictor", page_icon="💧", layout="wide")


# ---------------------------------------------------------------------------
# Data loading and preparation
# ---------------------------------------------------------------------------
@st.cache_data(show_spinner=False)
def load_demo_data(n_samples: int) -> pd.DataFrame:
    return generate_synthetic_pump_data(n_samples=n_samples, seed=RANDOM_SEED)


@st.cache_data(show_spinner=False)
def load_uploaded_data(values_bytes: bytes, labels_bytes: bytes | None) -> pd.DataFrame:
    from io import BytesIO

    values = pd.read_csv(BytesIO(values_bytes))
    if labels_bytes is not None:
        labels = pd.read_csv(BytesIO(labels_bytes))
        if "id" in values.columns and "id" in labels.columns:
            values = values.merge(labels, on="id", how="inner")
        else:
            values[TARGET_COL] = labels[TARGET_COL].values
    return values


def clean_raw(df: pd.DataFrame) -> pd.DataFrame:
    """Treat the zero placeholders of the Pump It Up data as missing values."""
    out = df.copy()
    if "construction_year" in out.columns:
        out.loc[out["construction_year"] == 0, "construction_year"] = np.nan
    if "longitude" in out.columns:
        out.loc[out["longitude"] == 0, "longitude"] = np.nan
    if "latitude" in out.columns:
        out.loc[out["latitude"].between(-1e-6, 1e-6), "latitude"] = np.nan
    return out


def engineer(df: pd.DataFrame) -> pd.DataFrame:
    out = add_pump_age(df)
    out = add_date_features(out)
    out = add_geographical_features(out)
    for col in ["pump_age_category", "elevation_category", "recorded_season"]:
        if col in out.columns:
            out[col] = out[col].astype("object")
    return out


def select_features(df: pd.DataFrame) -> tuple[list[str], list[str]]:
    numeric = [c for c in NUMERIC_CANDIDATES if c in df.columns]
    categorical = [
        c
        for c in CATEGORICAL_CANDIDATES
        if c in df.columns and df[c].nunique(dropna=True) <= MAX_CATEGORIES
    ]
    return numeric, categorical


# ---------------------------------------------------------------------------
# Model training
# ---------------------------------------------------------------------------
def make_classifier(name: str):
    if name == "Random Forest":
        return RandomForestClassifier(
            n_estimators=100,
            max_depth=20,
            class_weight="balanced",
            random_state=RANDOM_SEED,
            n_jobs=-1,
        )
    if name == "XGBoost":
        from xgboost import XGBClassifier

        return XGBClassifier(
            n_estimators=200,
            max_depth=8,
            learning_rate=0.1,
            subsample=0.9,
            colsample_bytree=0.8,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            eval_metric="mlogloss",
        )
    if name == "LightGBM":
        from lightgbm import LGBMClassifier

        return LGBMClassifier(
            n_estimators=500,
            learning_rate=0.05,
            num_leaves=63,
            random_state=RANDOM_SEED,
            n_jobs=-1,
            verbose=-1,
        )
    raise ValueError(f"Unknown model: {name}")


@st.cache_resource(show_spinner=False)
def train_models(
    data_key: str,
    _df: pd.DataFrame,
    model_names: tuple[str, ...],
    test_size: float,
):
    """Train the selected models on a stratified split and evaluate them."""
    numeric, categorical = select_features(_df)
    X = _df[numeric + categorical]
    encoder = LabelEncoder().fit(_df[TARGET_COL])
    y = encoder.transform(_df[TARGET_COL])

    X_train, X_val, y_train, y_val = train_test_split(
        X, y, test_size=test_size, stratify=y, random_state=RANDOM_SEED
    )

    results, fitted = [], {}
    for name in model_names:
        pipeline = Pipeline(
            steps=[
                ("preprocessor", build_preprocess_pipeline(numeric, categorical)),
                ("classifier", make_classifier(name)),
            ]
        )
        pipeline.fit(X_train, y_train)
        y_pred = pipeline.predict(X_val)
        metrics = compute_metrics(
            pd.Series(encoder.inverse_transform(y_val)),
            pd.Series(encoder.inverse_transform(y_pred)),
        )
        results.append({"Model": name, "Accuracy": metrics["accuracy"], "Macro F1": metrics["f1_macro"]})
        fitted[name] = pipeline

    results_df = pd.DataFrame(results).sort_values("Accuracy", ascending=False).reset_index(drop=True)
    return {
        "results": results_df,
        "models": fitted,
        "encoder": encoder,
        "numeric": numeric,
        "categorical": categorical,
        "X_val": X_val,
        "y_val": y_val,
        "n_train": len(X_train),
    }


def feature_importances(pipeline: Pipeline) -> pd.DataFrame:
    preprocessor = pipeline.named_steps["preprocessor"]
    classifier = pipeline.named_steps["classifier"]
    names = list(preprocessor.get_feature_names_out())
    names = [n.split("__", 1)[-1] for n in names]
    importances = np.asarray(classifier.feature_importances_, dtype=float)
    if importances.sum() > 0:
        importances = importances / importances.sum()
    return (
        pd.DataFrame({"feature": names, "importance": importances})
        .sort_values("importance", ascending=False)
        .reset_index(drop=True)
    )


# ---------------------------------------------------------------------------
# Sidebar
# ---------------------------------------------------------------------------
st.sidebar.title("💧 PumpPredictor")
st.sidebar.caption("Water pump status classification for the DrivenData *Pump It Up* challenge.")

source = st.sidebar.radio("Data source", ["Demo data (synthetic)", "Upload DrivenData CSVs"])

raw_df: pd.DataFrame | None = None
is_demo = source.startswith("Demo")

if is_demo:
    n_demo = st.sidebar.slider("Demo rows", 500, 5000, 2000, step=500)
    raw_df = load_demo_data(n_demo)
    data_key = f"demo-{n_demo}"
else:
    st.sidebar.markdown(
        "Download the files from "
        "[DrivenData](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/data/) "
        "and upload them here."
    )
    values_file = st.sidebar.file_uploader("Training set values (CSV)", type="csv")
    labels_file = st.sidebar.file_uploader("Training set labels (CSV)", type="csv")
    if values_file is not None:
        raw_df = load_uploaded_data(
            values_file.getvalue(), labels_file.getvalue() if labels_file else None
        )
        data_key = f"upload-{values_file.name}-{values_file.size}-{labels_file.size if labels_file else 0}"
        if TARGET_COL not in raw_df.columns:
            st.sidebar.error(f"No `{TARGET_COL}` column found. Please upload the labels file too.")
            raw_df = None

if raw_df is not None and not is_demo and len(raw_df) > 20000:
    sample_n = st.sidebar.slider(
        "Rows used for training",
        5000,
        len(raw_df),
        min(30000, len(raw_df)),
        step=5000,
        help="A smaller sample trains faster on the free hosting tier.",
    )
    if sample_n < len(raw_df):
        raw_df = raw_df.sample(n=sample_n, random_state=RANDOM_SEED)
        data_key += f"-sample{sample_n}"

model_choice = st.sidebar.multiselect(
    "Models", ["Random Forest", "XGBoost", "LightGBM"], default=["Random Forest", "XGBoost", "LightGBM"]
)
test_size = st.sidebar.slider("Validation share", 0.1, 0.4, 0.2, step=0.05)

st.sidebar.divider()
st.sidebar.markdown(
    "[Source code on GitHub](https://github.com/eboekenh/PumpPredictor) · Built by Ecem Bökenheide"
)

# ---------------------------------------------------------------------------
# Main page
# ---------------------------------------------------------------------------
st.title("Predicting Water Pump Failures in Tanzania")
st.write(
    "Multi-class classification of water points into **functional**, "
    "**functional needs repair** and **non functional**, based on location, "
    "construction and management features."
)

if raw_df is None:
    st.info("Upload the DrivenData training values and labels in the sidebar to start.")
    st.stop()

if is_demo:
    st.warning(
        "You are looking at **synthetic demo data**. Its labels are random, so the "
        "model scores here are close to chance and say nothing about real performance. "
        "Upload the DrivenData files in the sidebar to reproduce the real results."
    )

df = engineer(clean_raw(raw_df))

tab_data, tab_models, tab_predict, tab_about = st.tabs(
    ["Explore data", "Compare models", "Predict a pump", "About"]
)

# --- Explore data -----------------------------------------------------------
with tab_data:
    counts = df[TARGET_COL].value_counts()
    cols = st.columns(4)
    cols[0].metric("Water points", f"{len(df):,}")
    for col, status in zip(cols[1:], STATUS_ORDER):
        share = counts.get(status, 0) / len(df)
        col.metric(status.capitalize(), f"{share:.0%}")

    left, right = st.columns(2)
    with left:
        st.subheader("Status distribution")
        st.pyplot(plot_target_distribution(df, TARGET_COL), clear_figure=True)
    with right:
        st.subheader("Water points on the map")
        geo = df.dropna(subset=["latitude", "longitude"])[["latitude", "longitude", TARGET_COL]]
        geo = geo.sample(n=min(len(geo), 5000), random_state=RANDOM_SEED)
        geo["color"] = geo[TARGET_COL].map(STATUS_COLORS).fillna("#888888")
        st.map(geo, latitude="latitude", longitude="longitude", color="color", size=400)
        st.caption("🟢 functional · 🟡 needs repair · 🔴 non functional (max. 5,000 points shown)")

    _, categorical_cols = select_features(df)
    if categorical_cols:
        st.subheader("Status by feature")
        feature = st.selectbox("Categorical feature", categorical_cols)
        crosstab = pd.crosstab(df[feature], df[TARGET_COL], normalize="index")
        crosstab = crosstab.reindex(columns=[s for s in STATUS_ORDER if s in crosstab.columns])
        st.bar_chart(crosstab, color=[STATUS_COLORS[s] for s in crosstab.columns], horizontal=True)

# --- Compare models ---------------------------------------------------------
with tab_models:
    if not model_choice:
        st.info("Select at least one model in the sidebar.")
    else:
        with st.spinner("Training models..."):
            trained = train_models(data_key, df, tuple(model_choice), test_size)

        st.subheader("Validation results")
        st.caption(
            f"Stratified split: {trained['n_train']:,} training rows, "
            f"{len(trained['X_val']):,} validation rows."
        )
        st.dataframe(
            trained["results"].style.format({"Accuracy": "{:.1%}", "Macro F1": "{:.3f}"}),
            hide_index=True,
            width="stretch",
        )

        best_name = trained["results"].iloc[0]["Model"]
        inspect = st.selectbox(
            "Inspect model", list(trained["models"].keys()), index=list(trained["models"].keys()).index(best_name)
        )
        pipeline = trained["models"][inspect]
        encoder = trained["encoder"]

        left, right = st.columns(2)
        with left:
            st.subheader("Confusion matrix")
            y_true = encoder.inverse_transform(trained["y_val"])
            y_pred = encoder.inverse_transform(pipeline.predict(trained["X_val"]))
            st.pyplot(plot_confusion_matrix(y_true, y_pred, labels=list(encoder.classes_)), clear_figure=True)
        with right:
            st.subheader("Top 15 features")
            importance = feature_importances(pipeline).head(15).set_index("feature")
            st.bar_chart(importance, horizontal=True)

# --- Predict a pump ---------------------------------------------------------
with tab_predict:
    if not model_choice:
        st.info("Select at least one model in the sidebar.")
    else:
        trained = train_models(data_key, df, tuple(model_choice), test_size)
        best_name = trained["results"].iloc[0]["Model"]
        pipeline = trained["models"][best_name]
        encoder = trained["encoder"]
        st.write(f"Describe a water point. The prediction uses the best model: **{best_name}**.")

        # Start from a typical row and let the user change the key fields.
        base = {}
        for col in trained["numeric"]:
            base[col] = float(df[col].median()) if df[col].notna().any() else 0.0
        for col in trained["categorical"]:
            base[col] = df[col].mode().iloc[0] if df[col].notna().any() else "unknown"

        raw_inputs = {}
        with st.form("predict"):
            c1, c2, c3 = st.columns(3)
            with c1:
                if "construction_year" in df.columns:
                    years = df["construction_year"].dropna()
                    raw_inputs["construction_year"] = st.number_input(
                        "Construction year",
                        int(years.min()) if len(years) else 1960,
                        2013,
                        int(years.median()) if len(years) else 2000,
                    )
                if "gps_height" in df.columns:
                    raw_inputs["gps_height"] = st.number_input(
                        "Altitude (m)", -100, 3000, int(df["gps_height"].median())
                    )
                if "population" in df.columns:
                    raw_inputs["population"] = st.number_input(
                        "Population around the well", 0, 30000, int(df["population"].median())
                    )
            with c2:
                if "latitude" in df.columns:
                    raw_inputs["latitude"] = st.number_input(
                        "Latitude", -12.0, -0.5, float(round(df["latitude"].median(), 3)), step=0.1
                    )
                if "longitude" in df.columns:
                    raw_inputs["longitude"] = st.number_input(
                        "Longitude", 29.0, 41.0, float(round(df["longitude"].median(), 3)), step=0.1
                    )
                if "amount_tsh" in df.columns:
                    raw_inputs["amount_tsh"] = st.number_input(
                        "Total static head (amount_tsh)", 0.0, 50000.0, float(df["amount_tsh"].median())
                    )
            with c3:
                shown = [
                    c
                    for c in [
                        "quantity",
                        "waterpoint_type",
                        "extraction_type_class",
                        "extraction_type",
                        "payment_type",
                        "water_quality",
                        "basin",
                    ]
                    if c in trained["categorical"]
                ][:4]
                for col in shown:
                    options = sorted(df[col].dropna().astype(str).unique())
                    default = str(base[col])
                    raw_inputs[col] = st.selectbox(
                        col.replace("_", " ").capitalize(),
                        options,
                        index=options.index(default) if default in options else 0,
                    )
            submitted = st.form_submit_button("Predict status", type="primary")

        if submitted:
            row = raw_df.iloc[[0]].copy()
            for col, value in raw_inputs.items():
                row[col] = value
            row = engineer(clean_raw(row))
            for col in trained["numeric"] + trained["categorical"]:
                if col not in row.columns or pd.isna(row[col].iloc[0]):
                    row[col] = base[col]
            features = row[trained["numeric"] + trained["categorical"]]
            proba = pipeline.predict_proba(features)[0]
            label = encoder.inverse_transform([int(np.argmax(proba))])[0]
            st.markdown(
                f"### Predicted status: <span style='color:{STATUS_COLORS.get(label, '#333')}'>{label}</span>",
                unsafe_allow_html=True,
            )
            probs = pd.DataFrame({"probability": proba}, index=encoder.classes_)
            st.bar_chart(probs, horizontal=True)
            if is_demo:
                st.caption("Demo data has random labels, so this prediction is for illustration only.")

# --- About ------------------------------------------------------------------
with tab_about:
    st.markdown(
        """
**Problem.** Predict whether a Tanzanian water point is functional, needs repair or is
non functional, so that maintenance teams can prioritise visits. The DrivenData
dataset contains 59,400 labelled water points with about 40 features.

**Pipeline.** Zero placeholders are treated as missing values, then the app adds
engineered features from the `pumpitup` package (pump age, recording month and
season, distance from the centre of Tanzania, elevation category). Numeric columns
are median-imputed and categorical columns are one-hot encoded inside a scikit-learn
pipeline, so the validation rows never influence preprocessing.

**Models.** Random Forest (balanced class weights), XGBoost and LightGBM, evaluated
on a stratified hold-out split with accuracy and macro F1. Macro F1 matters here
because the *needs repair* class is rare (about 7 %).

**Data.** The competition data is not redistributed in this repository. Upload your
own copy from DrivenData in the sidebar.

Source code: [github.com/eboekenh/PumpPredictor](https://github.com/eboekenh/PumpPredictor)
"""
    )
