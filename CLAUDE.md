# CLAUDE.md

This file provides guidance to Claude Code (claude.ai/code) when working with code in this repository.

## Commands

All project code now lives under `Customer_Churn_Prediction/` (app entry points, `src/`, `pages/`, `data/`, `models/`, `plots/`, `config/`, `notebooks/`, `reports/`). Run everything from inside that folder — relative data/model/plot paths depend on it being the working directory.

Install dependencies:
```
cd Customer_Churn_Prediction
pip install -r requirements.txt
```

Run the Streamlit dashboard (primary user-facing app):
```
cd Customer_Churn_Prediction
streamlit run app.py
```

Run the batch pipeline (data download → clean → EDA → visualize → train models):
```
cd Customer_Churn_Prediction
python main.py --all          # full pipeline
python main.py --step 1       # download raw data only
python main.py --step 2       # clean/preprocess data
python main.py --step 3       # EDA (prints stats/insights)
python main.py --step 4       # generate plots into plots/
python main.py --step 5       # train models, save to models/
```

There is no test suite, linter, or CI config in this repo — verify changes by running the app or pipeline directly.

## Architecture

There are **two parallel, overlapping implementations** of the same churn-analysis workflow. Be aware of both when making changes:

1. **`app.py`** — a self-contained, monolithic Streamlit app. It does its own data loading, preprocessing (`preprocess_for_ml`), model training, and prediction logic inline rather than importing from `src/`. This is what actually runs when a user does `streamlit run app.py`.
2. **`main.py` + `src/`** — a scripted pipeline intended for offline batch processing, split into stages:
   - `src/data/download_data.py` — downloads the IBM/Kaggle Telco churn CSV (falls back to generating synthetic sample data if the download fails) and loads it from `data/raw/`.
   - `src/preprocessing/clean_data.py` (`DataCleaner`) — handles missing `TotalCharges`, converts dtypes, label-encodes categorical columns (Yes/No → 1/0, Contract/PaymentMethod/InternetService → ordinal ints), and engineers features (`tenure_group`, `avg_charges`, `charge_diff`, `total_services`). Writes `data/processed/cleaned_data.csv`.
   - `pages/eda.py` (`EDAAnalyzer`, `perform_eda`) — summary stats, churn distribution, numeric/categorical breakdowns, correlations, and text insights.
   - `src/visualization/plots.py` — generates the PNG charts saved under `plots/`.
   - `src/models/train_model.py` (`ChurnModelTrainer`, `train_models`) — trains Logistic Regression / Decision Tree / Random Forest / Gradient Boosting, cross-validates, picks the best by ROC-AUC, and saves it to `models/<Model_Name>_model.pkl` plus `models/feature_columns.pkl` (the exact feature column order/names required at inference time).

`src/analysis/__init__.py` re-exports `EDAAnalyzer`/`perform_eda` via `from ...pages.eda import ...` — this reaches up out of the `src` package into the top-level `pages` module. Treat `pages/eda.py` as the actual source of truth for EDA logic, not `src/analysis/`.

Both `app.py`'s training path and `src/models/train_model.py` only feed numeric columns into the models (`select_dtypes(include=['int64','float64'])`) — any new categorical feature needs explicit encoding before it will be picked up.

Live prediction (in `app.py`, "🎯 Live Prediction" page) reconstructs a single-row feature vector matching the training encodings by hand, reindexes it against `models/feature_columns.pkl`, and loads `models/Random_Forest_model.pkl` (falling back to a Logistic Regression model) for inference. If you add/rename a feature in the training path, this manual encoding block must be updated to match or predictions will silently misalign columns.

Configuration values (dataset URL, encoding choices, model hyperparameters, tenure bins, output paths) are declared in `config/settings.yaml`, but note this file is **not currently read by any code** — the same values are hardcoded independently in `app.py`, `src/preprocessing/clean_data.py`, and `src/models/train_model.py`. Update all relevant places together, or wire up `settings.yaml` if consolidating.

Data flow on disk: `data/raw/telco_customer_churn.csv` → `data/processed/cleaned_data.csv` → `plots/*.png` / `models/*.pkl`.
