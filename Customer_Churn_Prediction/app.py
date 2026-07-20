"""
Customer Churn Prediction - Advanced Streamlit Dashboard
=========================================================
A comprehensive, interactive dashboard for churn analysis,
model training, and live prediction.
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report, roc_curve
)
import joblib
import os
from pathlib import Path

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="Customer Churn Prediction",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS: clean black & white two-tone design.
# Widget chrome (selectbox, slider, dataframe grid, etc.) is kept light via
# .streamlit/config.toml so its default text stays readable against our
# overrides here regardless of the viewer's OS light/dark preference.
st.markdown("""
<style>

/* ===== HIDE DEFAULT MULTIPAGE NAV (app / eda) ===== */
[data-testid="stSidebarNav"] {
    display: none;
}

/* ===== MAIN APP BACKGROUND: white surface, black text ===== */
.stApp {
    background: #ffffff;
    color: #000000;
    font-family: 'Segoe UI', sans-serif;
}

.block-container {
    padding-top: 2rem;
    max-width: 1100px;
}

/* ===== SIDEBAR: black surface, white text ===== */
[data-testid="stSidebar"] {
    background: #000000;
}

[data-testid="stSidebar"] label,
[data-testid="stSidebar"] h1,
[data-testid="stSidebar"] h2,
[data-testid="stSidebar"] h3,
[data-testid="stSidebar"] p,
[data-testid="stSidebar"] span,
[data-testid="stSidebar"] div[data-testid="stMarkdownContainer"] {
    color: #ffffff !important;
}

[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {
    color: #999999 !important;
    font-weight: 600;
    text-transform: uppercase;
    font-size: 12px;
    letter-spacing: 0.05em;
}

[data-testid="stSidebar"] .stRadio label {
    padding: 4px 0;
}

[data-testid="stSidebar"] hr {
    border-color: #333333;
}

/* Sidebar status alerts keep their own light background, so force dark text
   (not the blanket white above) to stay readable on that light surface. */
[data-testid="stSidebar"] .stAlert p {
    color: #000000 !important;
}

/* ===== HEADINGS: black text on the white surface ===== */
h1, h2, h3, h4 {
    color: #000000 !important;
    font-weight: 700;
}

/* ===== BODY TEXT ===== */
.stApp p, .stApp span, .stApp li {
    color: #1a1a1a;
}

hr {
    border-color: #dddddd;
}

/* ===== METRICS: white card, black border/text ===== */
[data-testid="stMetric"] {
    background: #ffffff;
    border: 1px solid #000000;
    padding: 18px;
    border-radius: 4px;
}

[data-testid="stMetricLabel"] {
    color: #555555 !important;
    font-weight: 600;
}

[data-testid="stMetricValue"] {
    color: #000000 !important;
    font-size: 28px;
    font-weight: 700;
}

/* ===== BUTTONS: black fill, white text ===== */
.stButton > button {
    background-color: #000000 !important;
    color: #ffffff !important;
    border-radius: 4px !important;
    border: 1px solid #000000 !important;
    font-weight: 600 !important;
    padding: 12px !important;
    opacity: 1 !important;
    transition: background-color 0.15s ease;
}

.stButton > button * {
    color: #ffffff !important;
    fill: #ffffff !important;
    opacity: 1 !important;
}

.stButton > button:hover {
    background-color: #333333 !important;
    color: #ffffff !important;
    border: 1px solid #333333 !important;
}

/* ===== DATAFRAMES ===== */
[data-testid="stDataFrame"] {
    border: 1px solid #000000;
    border-radius: 4px;
    overflow: hidden;
}

/* ===== TABS ===== */
.stTabs [data-baseweb="tab-list"] {
    gap: 4px;
}

.stTabs [data-baseweb="tab"] {
    color: #000000;
    background: #ffffff;
    border-radius: 4px 4px 0 0;
    border: 1px solid #000000;
    border-bottom: none;
    padding: 8px 16px;
}

.stTabs [data-baseweb="tab"] p {
    color: #000000 !important;
}

.stTabs [aria-selected="true"] {
    color: #ffffff !important;
    background: #000000 !important;
    font-weight: 600;
}

.stTabs [aria-selected="true"] p {
    color: #ffffff !important;
}

/* ===== ALERT BOXES: white surface, black border/text, on the main area ===== */
.stApp .stAlert {
    border-radius: 4px;
    border: 1px solid #000000 !important;
    background: #ffffff !important;
}

.stApp .stAlert p {
    color: #000000 !important;
}

/* ===== HERO SECTION (dark banner block): text must stay light regardless
   of the generic .stApp p rule below, since these live on a black background ===== */
.hero-banner h1 {
    color: #ffffff !important;
}

.hero-banner p.hero-text {
    color: #cccccc !important;
    opacity: 1 !important;
}

</style>
""", unsafe_allow_html=True)

# ============================================================
# HELPER FUNCTIONS
# ============================================================

@st.cache_data
def load_data():
    """Load the cleaned dataset."""
    data_path = "data/processed/cleaned_data.csv"
    if os.path.exists(data_path):
        return pd.read_csv(data_path)
    else:
        # Try raw data
        raw_path = "data/raw/telco_customer_churn.csv"
        if os.path.exists(raw_path):
            return pd.read_csv(raw_path)
        return None

@st.cache_data
def load_raw_data():
    """Load raw data for EDA."""
    raw_path = "data/raw/telco_customer_churn.csv"
    if os.path.exists(raw_path):
        return pd.read_csv(raw_path)
    return None

def preprocess_for_ml(df):
    """Prepare data for machine learning."""
    # Exclude non-feature columns
    exclude_cols = ['customerID', 'tenure_group']
    feature_cols = [c for c in df.columns if c not in exclude_cols + ['Churn']]

    # Select numeric columns
    X = df[feature_cols].select_dtypes(include=['int64', 'float64'])
    y = df['Churn']

    # Handle NaN
    X = X.fillna(X.median())

    return X, y

def train_model(model_type, X_train, y_train, X_test, y_test):
    """Train a model and return results."""
    models = {
        'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42, class_weight='balanced'),
        'Decision Tree': DecisionTreeClassifier(max_depth=10, min_samples_split=5, random_state=42, class_weight='balanced'),
        'Random Forest': RandomForestClassifier(n_estimators=100, max_depth=10, random_state=42, class_weight='balanced', n_jobs=-1),
        'Gradient Boosting': GradientBoostingClassifier(n_estimators=100, max_depth=5, learning_rate=0.1, random_state=42)
    }

    model = models[model_type]
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    y_prob = model.predict_proba(X_test)[:, 1]

    metrics = {
        'accuracy': accuracy_score(y_test, y_pred),
        'precision': precision_score(y_test, y_pred),
        'recall': recall_score(y_test, y_pred),
        'f1': f1_score(y_test, y_pred),
        'roc_auc': roc_auc_score(y_test, y_prob)
    }

    return model, metrics, y_pred, y_prob

def get_feature_importance(model, feature_names):
    """Get feature importance from model."""
    if hasattr(model, 'feature_importances_'):
        importance = pd.DataFrame({
            'Feature': feature_names,
            'Importance': model.feature_importances_
        }).sort_values('Importance', ascending=False)
        return importance
    return None
# Initialize page state
if "page" not in st.session_state:
    st.session_state.page = "Home"

# ============================================================
# SIDEBAR NAVIGATION
# ============================================================

st.sidebar.markdown("""
<div style="text-align: center; padding: 20px 0 24px; border-bottom: 1px solid #333333;">
    <h3 style="color: #ffffff !important; margin: 0; letter-spacing: 0.02em;">Churn Prediction</h3>
    <p style="color: #999999 !important; font-size: 12px; margin-top: 4px;">Analytics Dashboard</p>
</div>
""", unsafe_allow_html=True)

page = st.sidebar.radio(
    "Navigation",
    ["Home", "EDA", "Model Training", "Live Prediction", "Insights"],
    index=["Home", "EDA", "Model Training", "Live Prediction", "Insights"].index(st.session_state.page)
)

st.session_state.page = page

st.sidebar.markdown("---")
st.sidebar.markdown("### Data Status")
df = load_data()
if df is not None:
    st.sidebar.success(f"Data loaded: {df.shape[0]} rows")
else:
    st.sidebar.error("No data found")
    st.stop()

# ============================================================
# HOME PAGE
# ============================================================

if page == "Home":
    st.markdown("""
    <div class="hero-banner" style="text-align: center; padding: 40px 20px; background: #000000;
                border-radius: 4px; margin-bottom: 8px;">
        <h1 style="font-size: 40px; margin-bottom: 16px;">Customer Churn Prediction</h1>
        <p class="hero-text" style="font-size: 18px; max-width: 760px; margin: 0 auto;">
            An analytics dashboard for predicting customer churn using
            machine learning. Explore data, train models, and make predictions.
        </p>
    </div>
    """, unsafe_allow_html=True)

    # Quick Stats
    col1, col2, col3, col4 = st.columns(4)

    with col1:
        st.metric("Total Customers", f"{df.shape[0]:,}", delta=None)
    with col2:
        churn_rate = df['Churn'].mean() * 100
        st.metric("Churn Rate", f"{churn_rate:.1f}%", delta=None)
    with col3:
        st.metric("Features", df.shape[1], delta=None)
    with col4:
        st.metric("Services", 21, delta=None)

    st.markdown("---")

    # Quick Actions
    st.markdown("### Quick Actions")
    col1, col2, col3 = st.columns(3)

    with col1:
        if st.button("Explore Data (EDA)", use_container_width=True):
            st.session_state.page = "EDA"

    with col2:
        if st.button("Train Models", use_container_width=True):
            st.session_state.page = "Model Training"

    with col3:
        if st.button("Make Prediction", use_container_width=True):
            st.session_state.page = "Live Prediction"
    # Recent Activity
    st.markdown("---")
    st.markdown("### Project Summary")

    col1, col2 = st.columns(2)

    with col1:
        st.info("""
        **Project Structure**
        - data/raw/ - Original dataset
        - data/processed/ - Cleaned data
        - plots/ - Visualizations
        - models/ - Trained models
        """)

    with col2:
        st.info("""
        **Features Analyzed**
        - Customer demographics
        - Service subscriptions
        - Account information
        - Payment methods
        - Tenure & charges
        """)

# ============================================================
# EDA PAGE
# ============================================================

elif page == "EDA":
    st.title("Exploratory Data Analysis")

    # Load raw data for original values
    raw_df = load_raw_data()
    if raw_df is None:
        raw_df = df

    # Tab structure for EDA
    tab1, tab2, tab3, tab4 = st.tabs(["Overview", "Demographics", "Charges", "Correlations"])

    with tab1:
        st.markdown("### Dataset Overview")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Data Shape")
            st.write(f"**Rows:** {df.shape[0]}")
            st.write(f"**Columns:** {df.shape[1]}")

        with col2:
            st.markdown("#### Data Types")
            st.write(f"**Numeric:** {len(df.select_dtypes(include=['int64', 'float64']).columns)}")
            st.write(f"**Categorical:** {len(df.select_dtypes(include=['object']).columns)}")

        st.markdown("---")
        st.markdown("#### Sample Data")
        st.dataframe(df.head(10), use_container_width=True)

    with tab2:
        st.markdown("### Customer Demographics")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Gender Distribution")
            if 'gender' in raw_df.columns:
                gender_counts = raw_df['gender'].value_counts()
                fig, ax = plt.subplots(figsize=(8, 5))
                colors = ['#ff6b6b', '#4ecdc4']
                bars = ax.bar(gender_counts.index, gender_counts.values, color=colors)
                ax.set_ylabel('Count')
                ax.set_title('Gender Distribution')
                for bar in bars:
                    height = bar.get_height()
                    ax.annotate(f'{int(height)}', xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3), textcoords="offset points", ha='center')
                st.pyplot(fig)

        with col2:
            st.markdown("#### Churn by Gender")
            if 'gender' in raw_df.columns and 'Churn' in raw_df.columns:
                gender_churn = raw_df.groupby('gender')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
                fig, ax = plt.subplots(figsize=(8, 5))
                colors = ['#ff6b6b', '#4ecdc4']
                bars = ax.bar(gender_churn.index, gender_churn.values, color=colors)
                ax.set_ylabel('Churn Rate (%)')
                ax.set_title('Churn Rate by Gender')
                for bar in bars:
                    height = bar.get_height()
                    ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3), textcoords="offset points", ha='center')
                st.pyplot(fig)

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Partner & Dependents")
            if 'Partner' in raw_df.columns:
                partner_counts = raw_df['Partner'].value_counts()
                fig, ax = plt.subplots(figsize=(8, 5))
                ax.pie(partner_counts.values, labels=partner_counts.index, autopct='%1.1f%%',
                      colors=['#667eea', '#764ba2'])
                ax.set_title('Partner Distribution')
                st.pyplot(fig)

        with col2:
            st.markdown("#### Senior Citizen")
            if 'SeniorCitizen' in raw_df.columns:
                sc_counts = raw_df['SeniorCitizen'].value_counts()
                fig, ax = plt.subplots(figsize=(8, 5))
                colors = ['#f093fb', '#f5576c']
                ax.pie(sc_counts.values, labels=['No', 'Yes'], autopct='%1.1f%%', colors=colors)
                ax.set_title('Senior Citizen Distribution')
                st.pyplot(fig)

    with tab3:
        st.markdown("### Charges Analysis")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Monthly Charges Distribution")
            if 'MonthlyCharges' in df.columns:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.hist(df['MonthlyCharges'], bins=30, color='#00d4ff', alpha=0.7, edgecolor='white')
                ax.axvline(df['MonthlyCharges'].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
                ax.set_xlabel('Monthly Charges ($)')
                ax.set_ylabel('Frequency')
                ax.set_title('Monthly Charges Distribution')
                ax.legend()
                st.pyplot(fig)

        with col2:
            st.markdown("#### Total Charges Distribution")
            if 'TotalCharges' in df.columns:
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.hist(df['TotalCharges'].dropna(), bins=30, color='#a855f7', alpha=0.7, edgecolor='white')
                ax.axvline(df['TotalCharges'].mean(), color='red', linestyle='--', linewidth=2, label='Mean')
                ax.set_xlabel('Total Charges ($)')
                ax.set_ylabel('Frequency')
                ax.set_title('Total Charges Distribution')
                ax.legend()
                st.pyplot(fig)

        st.markdown("---")

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("#### Churn by Monthly Charges")
            if 'MonthlyCharges' in df.columns and 'Churn' in df.columns:
                churned = df[df['Churn'] == 1]['MonthlyCharges']
                not_churned = df[df['Churn'] == 0]['MonthlyCharges']
                fig, ax = plt.subplots(figsize=(10, 5))
                ax.hist(not_churned, bins=30, alpha=0.7, label='Not Churned', color='#2ecc71')
                ax.hist(churned, bins=30, alpha=0.7, label='Churned', color='#e74c3c')
                ax.set_xlabel('Monthly Charges ($)')
                ax.set_ylabel('Frequency')
                ax.set_title('Monthly Charges by Churn Status')
                ax.legend()
                st.pyplot(fig)

        with col2:
            st.markdown("#### Churn by Tenure")
            if 'tenure' in df.columns and 'Churn' in df.columns:
                tenure_bins = [0, 12, 24, 48, 72]
                tenure_labels = ['0-12', '12-24', '24-48', '48+']
                df_temp = df.copy()
                df_temp['tenure_group'] = pd.cut(df_temp['tenure'], bins=tenure_bins, labels=tenure_labels)
                tenure_churn = df_temp.groupby('tenure_group')['Churn'].mean() * 100
                fig, ax = plt.subplots(figsize=(10, 5))
                colors = ['#e74c3c', '#f39c12', '#3498db', '#2ecc71']
                bars = ax.bar(tenure_churn.index.astype(str), tenure_churn.values, color=colors)
                ax.set_xlabel('Tenure (months)')
                ax.set_ylabel('Churn Rate (%)')
                ax.set_title('Churn Rate by Tenure')
                for bar in bars:
                    height = bar.get_height()
                    ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                               xytext=(0, 3), textcoords="offset points", ha='center')
                st.pyplot(fig)

    with tab4:
        st.markdown("### Feature Correlations")

        # Correlation heatmap
        numeric_df = df.select_dtypes(include=['int64', 'float64'])
        corr_matrix = numeric_df.corr()

        fig, ax = plt.subplots(figsize=(14, 12))
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(corr_matrix, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                   center=0, square=True, linewidths=0.5, cbar_kws={"shrink": 0.8}, ax=ax)
        ax.set_title('Feature Correlation Heatmap', fontsize=14)
        st.pyplot(fig)

        st.markdown("---")

        # Top correlations with Churn
        st.markdown("#### Top Correlations with Churn")
        if 'Churn' in corr_matrix.columns:
            churn_corr = corr_matrix['Churn'].drop('Churn').sort_values(ascending=False)
            corr_df = pd.DataFrame({'Feature': churn_corr.index, 'Correlation': churn_corr.values})
            st.dataframe(corr_df, use_container_width=True)

# ============================================================
# MODEL TRAINING PAGE
# ============================================================

elif page == "Model Training":
    st.title("Model Training & Comparison")

    st.markdown("Train and compare multiple machine learning models to find the best predictor for customer churn.")

    # Prepare data
    X, y = preprocess_for_ml(df)

    # Split data
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)

    st.markdown("---")

    # Model selection
    st.markdown("### Select Models to Train")

    col1, col2, col3, col4 = st.columns(4)

    with col1:
        train_lr = st.checkbox("Logistic Regression", value=True)
    with col2:
        train_dt = st.checkbox("Decision Tree", value=True)
    with col3:
        train_rf = st.checkbox("Random Forest", value=True)
    with col4:
        train_gb = st.checkbox("Gradient Boosting", value=True)

    # Train button
    if st.button("Train Models", type="primary"):
        results = {}

        progress_bar = st.progress(0)
        status_text = st.empty()

        if train_lr:
            status_text.text("Training Logistic Regression...")
            model, metrics, _, _ = train_model("Logistic Regression", X_train, y_train, X_test, y_test)
            results['Logistic Regression'] = {'model': model, 'metrics': metrics}
            progress_bar.progress(25)

        if train_dt:
            status_text.text("Training Decision Tree...")
            model, metrics, _, _ = train_model("Decision Tree", X_train, y_train, X_test, y_test)
            results['Decision Tree'] = {'model': model, 'metrics': metrics}
            progress_bar.progress(50)

        if train_rf:
            status_text.text("Training Random Forest...")
            model, metrics, _, _ = train_model("Random Forest", X_train, y_train, X_test, y_test)
            results['Random Forest'] = {'model': model, 'metrics': metrics}
            progress_bar.progress(75)

        if train_gb:
            status_text.text("Training Gradient Boosting...")
            model, metrics, _, _ = train_model("Gradient Boosting", X_train, y_train, X_test, y_test)
            results['Gradient Boosting'] = {'model': model, 'metrics': metrics}
            progress_bar.progress(100)

        status_text.text("Training complete.")

        # Display results
        st.markdown("---")
        st.markdown("### Model Comparison")

        # Create comparison dataframe
        comparison_data = []
        for name, result in results.items():
            m = result['metrics']
            comparison_data.append({
                'Model': name,
                'Accuracy': f"{m['accuracy']:.4f}",
                'Precision': f"{m['precision']:.4f}",
                'Recall': f"{m['recall']:.4f}",
                'F1-Score': f"{m['f1']:.4f}",
                'ROC-AUC': f"{m['roc_auc']:.4f}"
            })

        comparison_df = pd.DataFrame(comparison_data)
        st.dataframe(comparison_df, use_container_width=True)

        # Find best model
        best_model = max(results.items(), key=lambda x: x[1]['metrics']['roc_auc'])

        st.markdown("---")
        st.markdown(f"### Best Model: {best_model[0]}")

        col1, col2, col3, col4, col5 = st.columns(5)
        metrics = best_model[1]['metrics']

        with col1:
            st.metric("Accuracy", f"{metrics['accuracy']:.2%}")
        with col2:
            st.metric("Precision", f"{metrics['precision']:.2%}")
        with col3:
            st.metric("Recall", f"{metrics['recall']:.2%}")
        with col4:
            st.metric("F1-Score", f"{metrics['f1']:.2%}")
        with col5:
            st.metric("ROC-AUC", f"{metrics['roc_auc']:.2%}")

        # Feature importance
        st.markdown("---")
        st.markdown("### Feature Importance")

        if best_model[0] in ['Decision Tree', 'Random Forest', 'Gradient Boosting']:
            importance = get_feature_importance(best_model[1]['model'], X.columns)
            if importance is not None:
                fig, ax = plt.subplots(figsize=(10, 8))
                top_15 = importance.head(15)
                colors = plt.cm.viridis(np.linspace(0, 0.8, len(top_15)))
                ax.barh(top_15['Feature'], top_15['Importance'], color=colors)
                ax.set_xlabel('Importance')
                ax.set_title('Top 15 Feature Importance')
                ax.invert_yaxis()
                st.pyplot(fig)

        # Save best model
        os.makedirs('models', exist_ok=True)
        model_path = f"models/{best_model[0].replace(' ', '_')}_model.pkl"
        joblib.dump(best_model[1]['model'], model_path)
        joblib.dump(X.columns.tolist(), "models/feature_columns.pkl")
        st.success(f"Model saved to: {model_path}")

# ============================================================
# LIVE PREDICTION PAGE
# ============================================================

elif page == "Live Prediction":
    st.title("Live Churn Prediction")

    st.markdown("Enter customer details to predict if they are likely to churn.")

    st.markdown("---")

    # Create input form
    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Customer Information")
        gender = st.selectbox("Gender", ["Male", "Female"])
        senior_citizen = st.selectbox("Senior Citizen", ["No", "Yes"])
        partner = st.selectbox("Has Partner", ["No", "Yes"])
        dependents = st.selectbox("Has Dependents", ["No", "Yes"])
        tenure = st.slider("Tenure (months)", 0, 72, 12)

    with col2:
        st.markdown("#### Services")
        phone_service = st.selectbox("Phone Service", ["No", "Yes"])
        multiple_lines = st.selectbox("Multiple Lines", ["No", "Yes", "No phone service"])
        internet_service = st.selectbox("Internet Service", ["DSL", "Fiber optic", "No"])
        online_security = st.selectbox("Online Security", ["No", "Yes", "No internet service"])
        online_backup = st.selectbox("Online Backup", ["No", "Yes", "No internet service"])

    col3, col4 = st.columns(2)

    with col3:
        st.markdown("#### Account")
        contract = st.selectbox("Contract Type", ["Month-to-month", "One year", "Two year"])
        paperless_billing = st.selectbox("Paperless Billing", ["No", "Yes"])
        payment_method = st.selectbox("Payment Method",
            ["Electronic check", "Mailed check", "Bank transfer (automatic)", "Credit card (automatic)"])
        monthly_charges = st.number_input("Monthly Charges ($)", min_value=0, max_value=200, value=70)

    with col4:
        device_protection = st.selectbox("Device Protection", ["No", "Yes", "No internet service"])
        tech_support = st.selectbox("Tech Support", ["No", "Yes", "No internet service"])
        streaming_tv = st.selectbox("Streaming TV", ["No", "Yes", "No internet service"])
        streaming_movies = st.selectbox("Streaming Movies", ["No", "Yes", "No internet service"])

    st.markdown("---")

    # Prediction button
    if st.button("Predict Churn", type="primary"):
        # Prepare input data
        input_data = {
            'gender': 1 if gender == 'Male' else 0,
            'SeniorCitizen': 1 if senior_citizen == 'Yes' else 0,
            'Partner': 1 if partner == 'Yes' else 0,
            'Dependents': 1 if dependents == 'Yes' else 0,
            'tenure': tenure,
            'PhoneService': 1 if phone_service == 'Yes' else 0,
            'MultipleLines': 1 if multiple_lines == 'Yes' else 0,
            'InternetService': {'Fiber optic': 2, 'DSL': 1, 'No': 0}[internet_service],
            'OnlineSecurity': 1 if online_security == 'Yes' else 0,
            'OnlineBackup': 1 if online_backup == 'Yes' else 0,
            'DeviceProtection': 1 if device_protection == 'Yes' else 0,
            'TechSupport': 1 if tech_support == 'Yes' else 0,
            'StreamingTV': 1 if streaming_tv == 'Yes' else 0,
            'StreamingMovies': 1 if streaming_movies == 'Yes' else 0,
            'Contract': {'Month-to-month': 0, 'One year': 1, 'Two year': 2}[contract],
            'PaperlessBilling': 1 if paperless_billing == 'Yes' else 0,
            'PaymentMethod': {'Electronic check': 0, 'Mailed check': 1, 'Bank transfer (automatic)': 2, 'Credit card (automatic)': 3}[payment_method],
            'MonthlyCharges': monthly_charges,
            'TotalCharges': monthly_charges * tenure,
            'avg_charges': monthly_charges,
            'charge_diff': 0,
            'total_services': sum([1 if phone_service == 'Yes' else 0,
                                  1 if multiple_lines == 'Yes' else 0,
                                  1 if online_security == 'Yes' else 0,
                                  1 if online_backup == 'Yes' else 0,
                                  1 if device_protection == 'Yes' else 0,
                                  1 if tech_support == 'Yes' else 0,
                                  1 if streaming_tv == 'Yes' else 0,
                                  1 if streaming_movies == 'Yes' else 0])
        }

        # Create DataFrame
        input_df = pd.DataFrame([input_data])

        # Load feature columns used during training
        feature_columns_path = "models/feature_columns.pkl"
        if os.path.exists(feature_columns_path):
            X = joblib.load(feature_columns_path)
        else:
            st.error("Feature columns file not found. Please ensure 'feature_columns.pkl' exists in the 'models' directory.")
            st.stop()

        # Ensure columns match training data
        for col in X:
            if col not in input_df.columns:
                input_df[col] = 0

        input_df = input_df[X]

        # Try to load best model
        model_path = "models/Random_Forest_model.pkl"
        if not os.path.exists(model_path):
            model_path = "models/Logistic_Regression_model.pkl"

        if os.path.exists(model_path):
            model = joblib.load(model_path)
            prediction = model.predict(input_df)[0]
            probability = model.predict_proba(input_df)[0][1]

            st.markdown("---")

            col1, col2 = st.columns(2)

            with col1:
                if prediction == 1:
                    st.error("### Customer Likely to CHURN")
                else:
                    st.success("### Customer Likely to STAY")

            with col2:
                st.metric("Churn Probability", f"{probability:.1%}")

            # Recommendations
            st.markdown("---")
            st.markdown("### Recommendations")

            if prediction == 1:
                st.warning("""
                - Offer a longer-term contract with discount
                - Provide tech support add-on
                - Review monthly charges for potential reduction
                - Consider personalized retention offers
                """)
            else:
                st.info("""
                - Continue excellent service
                - Consider upselling additional services
                - Encourage contract upgrade to longer term
                - Build loyalty through rewards
                """)
        else:
            st.error("No trained model found. Please go to Model Training page first.")

# ============================================================
# INSIGHTS PAGE
# ============================================================

elif page == "Insights":
    st.title("Key Insights & Recommendations")

    # Calculate insights from data
    raw_df = load_raw_data()
    if raw_df is None:
        raw_df = df

    st.markdown("### Churn Analysis Summary")

    # Overall metrics
    col1, col2, col3 = st.columns(3)

    with col1:
        total_customers = len(raw_df)
        st.metric("Total Customers", f"{total_customers:,}")

    with col2:
        churned = raw_df[raw_df['Churn'] == 'Yes'] if 'Churn' in raw_df.columns else raw_df[raw_df['Churn'] == 1]
        churn_count = len(churned)
        st.metric("Churned Customers", f"{churn_count:,}")

    with col3:
        churn_rate = (churn_count / total_customers) * 100
        st.metric("Churn Rate", f"{churn_rate:.1f}%")

    st.markdown("---")

    # Key insights
    st.markdown("### Key Findings")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Contract Type Impact")
        if 'Contract' in raw_df.columns and 'Churn' in raw_df.columns:
            contract_churn = raw_df.groupby('Contract')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ['#e74c3c', '#f39c12', '#2ecc71']
            bars = ax.bar(contract_churn.index, contract_churn.values, color=colors)
            ax.set_ylabel('Churn Rate (%)')
            ax.set_title('Churn by Contract Type')
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points", ha='center')
            st.pyplot(fig)
            st.info("Month-to-month contracts have the highest churn rate. Consider offering incentives for longer contracts.")

    with col2:
        st.markdown("#### Tenure Impact")
        if 'tenure' in raw_df.columns and 'Churn' in raw_df.columns:
            tenure_bins = [0, 12, 24, 48, 72]
            tenure_labels = ['0-12', '12-24', '24-48', '48+']
            raw_df_temp = raw_df.copy()
            raw_df_temp['tenure_group'] = pd.cut(raw_df_temp['tenure'], bins=tenure_bins, labels=tenure_labels)
            tenure_churn = raw_df_temp.groupby('tenure_group')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
            fig, ax = plt.subplots(figsize=(8, 5))
            colors = ['#e74c3c', '#f39c12', '#3498db', '#2ecc71']
            bars = ax.bar(tenure_labels, tenure_churn.values, color=colors)
            ax.set_ylabel('Churn Rate (%)')
            ax.set_title('Churn by Tenure')
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}%', xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3), textcoords="offset points", ha='center')
            st.pyplot(fig)
            st.info("New customers (0-12 months) have higher churn. Focus on onboarding and early engagement.")

    st.markdown("---")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("#### Payment Method Impact")
        if 'PaymentMethod' in raw_df.columns and 'Churn' in raw_df.columns:
            payment_churn = raw_df.groupby('PaymentMethod')['Churn'].apply(lambda x: (x == 'Yes').mean() * 100)
            payment_churn = payment_churn.sort_values(ascending=True)
            fig, ax = plt.subplots(figsize=(8, 5))
            colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(payment_churn)))
            ax.barh(payment_churn.index, payment_churn.values, color=colors)
            ax.set_xlabel('Churn Rate (%)')
            ax.set_title('Churn by Payment Method')
            for i, (idx, val) in enumerate(payment_churn.items()):
                ax.annotate(f'{val:.1f}%', xy=(val, i), xytext=(5, 0), textcoords="offset points", va='center')
            st.pyplot(fig)
            st.warning("Electronic check users have highest churn. Encourage automatic payment methods.")

    with col2:
        st.markdown("#### Service Impact")
        service_cols = ['OnlineSecurity', 'TechSupport', 'OnlineBackup']
        service_impact = []
        for col in service_cols:
            if col in raw_df.columns and 'Churn' in raw_df.columns:
                with_service = raw_df[(raw_df[col] == 'Yes')]['Churn'].apply(lambda x: x == 'Yes').mean() * 100
                without_service = raw_df[(raw_df[col] == 'No')]['Churn'].apply(lambda x: x == 'Yes').mean() * 100
                service_impact.append({'Service': col, 'With': with_service, 'Without': without_service})

        if service_impact:
            service_df = pd.DataFrame(service_impact)
            fig, ax = plt.subplots(figsize=(8, 5))
            x = np.arange(len(service_df))
            width = 0.35
            ax.bar(x - width/2, service_df['With'], width, label='With Service', color='#2ecc71')
            ax.bar(x + width/2, service_df['Without'], width, label='Without Service', color='#e74c3c')
            ax.set_xticks(x)
            ax.set_xticklabels(service_df['Service'], rotation=45, ha='right')
            ax.set_ylabel('Churn Rate (%)')
            ax.set_title('Churn by Service Subscription')
            ax.legend()
            st.pyplot(fig)
            st.info("Customers with security & support services have lower churn. Bundle these services.")

    st.markdown("---")

    # Recommendations
    st.markdown("### Strategic Recommendations")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.success("""
        **1. Contract Optimization**
        - Offer discounts on annual contracts
        - Create loyalty rewards for 2-year contracts
        - Implement automatic renewal
        """)

    with col2:
        st.info("""
        **2. Service Bundling**
        - Bundle tech support + security
        - Offer family plans
        - Provide service upgrades
        """)

    with col3:
        st.warning("""
        **3. Payment Improvement**
        - Incentivize auto-pay enrollment
        - Offer payment method discounts
        - Send payment reminders
        """)

    st.markdown("---")

    st.markdown("### Next Steps")
    st.info("""
    1. **Implement retention programs** for high-risk customers
    2. **A/B test** contract pricing and terms
    3. **Monitor** key metrics weekly
    4. **Deploy** the prediction model in production
    5. **Collect feedback** from churned customers
    """)

# ============================================================
# FOOTER
# ============================================================

st.markdown("---")
st.markdown("""
<div style="text-align: center; padding: 20px; color: #666666;">
    <p>Customer Churn Prediction Dashboard | Built with Streamlit</p>
    <p style="font-size: 12px;">© 2026 Data Analytics Project</p>
</div>
""", unsafe_allow_html=True)
