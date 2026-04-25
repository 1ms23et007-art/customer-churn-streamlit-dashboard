# Customer Churn Prediction Project

A comprehensive data analysis project to predict customer churn using the Telco Customer Churn dataset from Kaggle.

## 📁 Project Structure

```
Customer_Churn_Prediction/
├── data/
│   └── raw/                    # Raw data storage
├── src/
│   ├── __init__.py
│   ├── data/
│   │   ├── __init__.py
│   │   └── download_data.py   # Download dataset from Kaggle
│   ├── preprocessing/
│   │   ├── __init__.py
│   │   └── clean_data.py      # Data cleaning & preprocessing
│   ├── analysis/
│   │   ├── __init__.py
│   │   └── eda.py             # Exploratory Data Analysis
│   ├── models/
│   │   ├── __init__.py
│   │   └── train_model.py     # ML model training
│   └── visualization/
│       ├── __init__.py
│       └── plots.py           # Visualization functions
├── notebooks/
│   └── EDA.ipynb              # Jupyter notebook for EDA
├── config/
│   └── settings.yaml          # Project configuration
├── main.py                    # Main execution script
├── requirements.txt           # Python dependencies
├── setup.py                   # Package setup
└── README.md                  # This file
```

## 🚀 Quick Start

### 1. Install Dependencies

```bash
pip install -r requirements.txt
```

### 2. Download Dataset

```bash
python src/data/download_data.py
```

### 3. Run Full Pipeline

```bash
python main.py
```

### 4. Explore Data (Jupyter)

```bash
jupyter notebook notebooks/EDA.ipynb
```

## 📊 Project Overview

### Dataset: Telco Customer Churn

- **Source**: [Kaggle - Telco Customer Churn](https://www.kaggle.com/datasets/blastchar/telco-customer-churn)
- **Records**: 7,043 customers
- **Features**: 21 columns

### Features Included:

| Category | Features |
|----------|----------|
| **Customer Info** | customerID, gender, SeniorCitizen, Partner, Dependents |
| **Services** | PhoneService, MultipleLines, InternetService, OnlineSecurity, OnlineBackup, DeviceProtection, TechSupport, StreamingTV, StreamingMovies |
| **Account** | tenure, Contract, PaperlessBilling, PaymentMethod, MonthlyCharges, TotalCharges |
| **Target** | Churn (Yes/No) |

## 🔬 Project Steps

### 1. Data Collection
- Download dataset from Kaggle API or direct link

### 2. Data Cleaning
- Handle missing values
- Convert categorical variables to numerical
- Feature engineering

### 3. Exploratory Data Analysis (EDA)
- Customer demographics analysis
- Service usage patterns
- Churn rate analysis by different segments

### 4. Model Building
- Logistic Regression
- Decision Tree
- Random Forest
- XGBoost (optional)

### 5. Evaluation
- Accuracy
- Precision & Recall
- F1-Score
- ROC-AUC

## 📈 Key Insights (Expected)

Based on typical analysis of this dataset:

1. **Contract Type**: Month-to-month customers have higher churn
2. **Tenure**: New customers (< 12 months) are more likely to churn
3. **Charges**: High monthly charges correlate with higher churn
4. **Services**: Customers without tech support/online security churn more

## 🛠️ Technologies Used

- **Python 3.8+**
- **Pandas** - Data manipulation
- **NumPy** - Numerical computing
- **Matplotlib/Seaborn** - Visualization
- **Scikit-learn** - Machine Learning
- **Jupyter** - Interactive analysis

## 📝 License

This project is for educational purposes. Dataset courtesy of IBM Sample Data Sets.

## 👤 Author

Created for Customer Churn Prediction analysis project.