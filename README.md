# Customer Churn Prediction & Analytics Dashboard

## Overview

This project presents a comprehensive end-to-end data analytics and machine learning system designed to analyze customer behavior and predict churn. The application integrates data preprocessing, exploratory analysis, model development, evaluation, and an interactive user interface into a single cohesive workflow.

Customer churn prediction is a critical problem in business analytics, as retaining existing customers is significantly more cost-effective than acquiring new ones. This system aims to assist in identifying at-risk customers and enabling data-driven decision-making for retention strategies.

---

## Objectives

* Analyze customer data to identify patterns influencing churn
* Build and evaluate multiple machine learning models for prediction
* Provide an interactive dashboard for data exploration and insights
* Enable real-time churn prediction based on user input

---

## System Architecture

The project follows a structured pipeline:

1. **Data Collection & Preprocessing**

   * Raw dataset ingestion
   * Handling missing values and inconsistencies
   * Feature encoding and transformation
   * Creation of a cleaned dataset for modeling

2. **Exploratory Data Analysis (EDA)**

   * Understanding feature distributions
   * Identifying relationships between variables
   * Extracting meaningful business insights

3. **Model Development**

   * Implementation of multiple classification algorithms
   * Training and validation using structured datasets

4. **Model Evaluation**

   * Performance comparison across models
   * Use of standard evaluation metrics

5. **Deployment Interface**

   * Interactive Streamlit dashboard
   * User-driven prediction system

---

## Machine Learning Models Used

The following models were implemented and evaluated:

* Logistic Regression
* Decision Tree Classifier
* Random Forest Classifier
* Gradient Boosting Classifier

These models were selected to provide a balance between interpretability, performance, and robustness.

---

## Evaluation Metrics

Model performance was assessed using:

* Accuracy
* Precision
* Recall
* F1 Score
* ROC Curve and AUC Score
* Confusion Matrix

These metrics provide a comprehensive understanding of classification performance, especially in imbalanced datasets.

---

## Features of the Application

* Interactive dashboard for exploring customer data
* Comparative analysis of different machine learning models
* Real-time prediction system based on user inputs
* Structured and modular codebase for scalability

---

## Project Structure

```
customer-churn/
│
├── app.py                  # Main Streamlit application
├── pages/                  # Additional dashboard pages (EDA, etc.)
├── src/                    # Core modules (preprocessing, modeling)
│   ├── preprocessing/
│   ├── models/
│   └── analysis/
│
├── models/                 # Trained model files
├── data/
│   └── processed/          # Cleaned dataset
│
├── plots/                  # Generated visualizations
├── notebooks/              # Exploratory notebooks
│
├── requirements.txt        # Dependencies
└── README.md
```

---

## How to Run the Project Locally

1. Clone the repository:

```
git clone https://github.com/YOUR_USERNAME/customer-churn-streamlit-dashboard.git
```

2. Navigate to the project directory:

```
cd customer-churn-streamlit-dashboard
```

3. Install dependencies:

```
pip install -r requirements.txt
```

4. Run the Streamlit application:

```
streamlit run app.py
```

5. Open the browser and go to:

```
http://localhost:8501
```

---

## Usage

* Navigate through different sections of the dashboard
* Explore insights derived from customer data
* Input customer details to obtain churn predictions
* Analyze model outputs and performance metrics

---

## Key Insights

The system identifies patterns in customer behavior that influence churn, enabling:

* Better understanding of customer retention challenges
* Identification of high-risk customer segments
* Support for strategic business decisions

---

## Limitations

* Model performance depends on data quality and feature engineering
* Encoded datasets may reduce interpretability for non-technical users
* Deployment version may vary based on environment configurations

---

## Future Improvements

* Integration with real-time data sources
* Advanced feature engineering techniques
* Hyperparameter tuning for improved model performance
* Enhanced UI/UX for better user interaction
* Deployment on scalable cloud infrastructure

---

## Authors

* Amogh P Patil
* Shamanth S Ninjoor

---

## License

This project is developed for academic purposes and is not intended for commercial use.

