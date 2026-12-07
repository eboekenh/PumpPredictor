# 💧 PumpPredictor: Predicting Water Pump Failures in Tanzania

Machine learning project for the [DrivenData "Pump It Up"](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/) challenge. The models classify Tanzanian water points as **functional**, **functional needs repair** or **non functional**, so that maintenance teams can decide which pumps to visit first.

[![Tests](https://github.com/eboekenh/PumpPredictor/actions/workflows/tests.yml/badge.svg)](https://github.com/eboekenh/PumpPredictor/actions/workflows/tests.yml)
![Python](https://img.shields.io/badge/Python-3.11+-blue.svg)
![scikit-learn](https://img.shields.io/badge/scikit--learn-ML-orange.svg)
![XGBoost](https://img.shields.io/badge/XGBoost-Boosting-red.svg)
![LightGBM](https://img.shields.io/badge/LightGBM-Boosting-brightgreen.svg)
![Streamlit](https://img.shields.io/badge/Streamlit-App-ff4b4b.svg)
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)

**Live demo:** [pumppredictor-tanzania.streamlit.app](https://pumppredictor-tanzania.streamlit.app)

---

## What is in this repository

| Part | Path | Purpose |
|------|------|---------|
| Streamlit app | `app/` | Interactive workflow: EDA, preprocessing, training, evaluation, predictions and maps |
| Analysis pipeline | `pump_analysis_full_pipeline.py` | End-to-end script: EDA → preprocessing → feature engineering → model comparison → submission file |
| Python package | `src/pumpitup/` + `scripts/` | Modular, tested building blocks (preprocessing, feature engineering, training, evaluation, plots) with a CLI |
| Tests | `tests/` | Unit and smoke tests for the package and the Streamlit pages, run in CI |

---

## Problem

Predict the status of a water point from about 40 features: location, construction year, extraction type, water quantity and quality, management and payment. The training data contains **59,400 water points**.

| Label | Meaning | Share |
|-------|---------|-------|
| ✅ `functional` | Pump works | 54% |
| ⚠️ `functional needs repair` | Works but needs maintenance | 7% |
| ❌ `non functional` | Pump is broken | 39% |

The rare *needs repair* class is the hardest part of the problem, so the results below report it separately.

---

## Results

### Analysis pipeline (`pump_analysis_full_pipeline.py`)

Validation results on a stratified 80/20 split of the DrivenData training data (`random_state=42`), reproduced by running the script end to end:

| Model | Accuracy | Weighted F1 | Weighted precision | Key settings |
|-------|----------|-------------|--------------------|--------------|
| **XGBoost** | **81.1%** | **0.801** | 0.807 | `n_estimators=200`, `max_depth=8`, `learning_rate=0.1` |
| Random Forest | 78.1% | 0.791 | 0.807 | `n_estimators=100`, `max_depth=20`, `class_weight='balanced'` |
| LightGBM | 74.8% | 0.767 | 0.804 | `n_estimators=200`, `num_leaves=31`, `class_weight='balanced'` |

The class-weighted Random Forest reaches a recall of 0.62 on *needs repair* (precision 0.36, macro F1 0.70). The class-weighted models trade overall accuracy for better recall on the rare class.

![Model comparison](docs/images/model_comparison.png)

![Top 20 features](docs/images/feature_importance.png)

Water quantity, location and the historical failure rate of the installer are the strongest signals.

### Model in the live app

The app ships with a separately trained XGBoost model (accuracy 76.2%, weighted F1 0.74 on its hold-out split). It is a smaller model (`n_estimators=50`, `max_depth=4`) and detects the *needs repair* class poorly (recall 0.13). You can retrain and compare models on the **Model Training** page.

---

## Interactive app

| Page | What it does |
|------|--------------|
| 🏠 Home | Dataset overview and upload of the DrivenData CSV files |
| 🔍 EDA | Target distribution, data types, missing values, correlations |
| ⚙️ Preprocessing | Data quality checks, imputation and outlier handling |
| 🤖 Model Training | Train and tune Random Forest, XGBoost, Extra Trees, AdaBoost, SVM and k-NN |
| 📊 Model Evaluation | Metrics, confusion matrices and model comparison |
| 🎯 Predictions | Single and batch predictions with the trained model |
| 🗺️ Geospatial Analysis | Interactive maps, density heatmap and regional analysis |

---

## Pipeline

```
Raw data → EDA → Preprocessing → Feature engineering → Model training → Evaluation → Prediction
```

- **Preprocessing:** median and mode imputation, zero placeholders (`construction_year`, `gps_height`, coordinates) treated as missing, label encoding, standard scaling
- **Feature engineering:** pump age and age category, recording month and season, Haversine distance from the centre of Tanzania, elevation category, per-group pump counts, average age and failure rate (region, basin, installer, scheme management, extraction type)
- **Models:** Random Forest, XGBoost and LightGBM compared on the same split with accuracy, precision, recall and F1

---

## Getting started

Python 3.11 or newer is required for the app.

```bash
git clone https://github.com/eboekenh/PumpPredictor.git
cd PumpPredictor
python -m venv venv
source venv/bin/activate
pip install -r app/requirements.txt
pip install -r requirements.txt
```

**Run the app**

```bash
streamlit run app/app.py
```

**Run the analysis pipeline.** Download the CSV files from [DrivenData](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/data/) into `data/` (see `data/README.md`), then:

```bash
python pump_analysis_full_pipeline.py
```

It writes the charts, `submission.csv` and the trained model to the working directory.

**Train with the CLI**

```bash
python scripts/train.py --train-csv data/training_set_values.csv --labels-csv data/training_set_labels.csv
python scripts/train.py   # without arguments it uses a synthetic dataset
```

**Run the tests**

```bash
pytest -q
```

---

## Project structure

```
PumpPredictor/
├── app/                              # Streamlit app
│   ├── app.py                        # Home page and data upload
│   ├── pages/                        # EDA, preprocessing, training, evaluation, predictions, maps
│   ├── src/                          # App components: data ingestion, transformation, training, prediction
│   ├── artifacts/                    # Trained model, preprocessor and processed data used by the app
│   └── requirements.txt              # Pinned app dependencies
├── pump_analysis_full_pipeline.py    # End-to-end analysis script
├── src/pumpitup/                     # Installable package (config, data, features, models, evaluation, plots)
├── scripts/                          # CLI: train.py, predict.py
├── tests/                            # pytest suite incl. Streamlit smoke tests
├── notebooks/01_eda_analysis.ipynb   # Exploratory notebook
├── docs/images/                      # Charts used in this README
└── .github/workflows/tests.yml       # CI
```

---

## Limitations

- **Leakage in the failure-rate features.** In the analysis script the per-group failure rates are computed on the full training data before the validation split, so the validation rows contribute to these features. The scores above are therefore likely somewhat optimistic. Computing the aggregates on the training split only would fix this.
- **Rare class.** *Functional needs repair* is only 7% of the data, and the models detect it much less reliably than the other two classes.
- **Shared demo model.** Retraining on the hosted demo replaces the model for every visitor until the app restarts.
- **Single prediction form.** Fields the form does not ask for are filled with neutral defaults, so single predictions are less precise than batch predictions on complete records.
- **Data.** The app includes processed copies of the DrivenData training data so the demo works without an upload. The data belongs to DrivenData and the Tanzanian Ministry of Water; check the [competition terms](https://www.drivendata.org/competitions/7/pump-it-up-data-mining-the-water-table/) before reusing it.

---

## Tech stack

Python · pandas · NumPy · scikit-learn · XGBoost · LightGBM · Streamlit · Plotly · Folium · Matplotlib · Seaborn · pytest · GitHub Actions

---

## License

[MIT](LICENSE) © Ecem Bökenheide
