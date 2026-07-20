🚀 Customer Churn Prediction & Analytics Dashboard

This project presents a complete end-to-end data analytics and machine learning solution for predicting customer churn using an interactive Streamlit dashboard.

It combines data preprocessing, exploratory data analysis (EDA), model building, evaluation, and real-time prediction into a single unified application.

📊 Key Features
🔍 Exploratory Data Analysis (EDA)
Churn distribution visualization
Feature-wise analysis (tenure, contract, services, etc.)
Correlation heatmaps
🤖 Machine Learning Models
Logistic Regression
Decision Tree
Random Forest
Gradient Boosting
📈 Model Evaluation
Accuracy, Precision, Recall, F1 Score
Confusion Matrix
ROC Curve & AUC Score
⚡ Live Prediction System
User input-based churn prediction
Real-time model inference
🛠️ Tech Stack
Python
Streamlit
Pandas, NumPy
Scikit-learn
Matplotlib & Seaborn

## Project Structure

```
Customer_Churn_Prediction/
├── app.py                     # Streamlit dashboard entry point (run this)
├── main.py                    # CLI batch pipeline entry point
├── config/
│   └── settings.yaml          # Shared config values (dataset URL, hyperparameters)
├── data/
│   ├── raw/                   # Original/downloaded dataset
│   └── processed/             # Cleaned dataset used by the app and training
├── models/                    # Trained model artifacts (.pkl) + feature_columns.pkl
├── plots/                     # Generated chart images from the batch pipeline
├── notebooks/
│   └── EDA.ipynb              # Exploratory analysis notebook
├── pages/
│   └── eda.py                 # EDA analysis logic (source of truth, see src/analysis)
├── reports/                   # Reserved for generated reports/exports
├── src/
│   ├── data/                  # Dataset download/load
│   ├── preprocessing/         # DataCleaner: missing values, encoding, feature engineering
│   ├── models/                # Model training pipeline (train_model.py)
│   ├── visualization/         # Batch plot generation (plots.py)
│   └── analysis/              # Re-exports EDAAnalyzer from pages/eda.py
├── tests/                     # Unit tests (pytest)
├── requirements.txt
└── setup.py
```

Note: `app.py` is self-contained and does not import from `src/` — see `CLAUDE.md` for the two parallel implementations (interactive app vs. batch pipeline).
