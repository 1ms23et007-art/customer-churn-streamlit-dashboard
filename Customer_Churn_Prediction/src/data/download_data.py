"""Data download module for Customer Churn dataset."""

import os
import requests
import pandas as pd
from pathlib import Path


# Dataset direct download URL (Kaggle)
DATASET_URL = "https://raw.githubusercontent.com/IBM/telco-customer-churn-on-icp4d/master/data/TelcoCustomerChurn.csv"

# Alternative URL from Kaggle dataset page
KAGGLE_DATASET_URL = "https://www.kaggle.com/api/v1/datasets/download/blastchar/telco-customer-churn"


def download_data(output_path: str = "data/raw") -> pd.DataFrame:
    """
    Download the Telco Customer Churn dataset.
    
    Args:
        output_path: Path to save the downloaded data
        
    Returns:
        DataFrame with the downloaded data
    """
    # Create output directory
    data_dir = Path(output_path)
    data_dir.mkdir(parents=True, exist_ok=True)
    
    output_file = data_dir / "telco_customer_churn.csv"
    
    print("=" * 60)
    print("Downloading Telco Customer Churn Dataset...")
    print("=" * 60)
    
    # Try to download from alternative source
    try:
        print("\n📥 Attempting to download from IBM GitHub repository...")
        response = requests.get(DATASET_URL, timeout=30)
        response.raise_for_status()
        
        # Save the data
        with open(output_file, 'wb') as f:
            f.write(response.content)
        
        print(f"✅ Dataset downloaded successfully!")
        print(f"📁 Saved to: {output_file}")
        
        # Load and return the data
        df = pd.read_csv(output_file)
        print(f"\n📊 Dataset Shape: {df.shape[0]} rows × {df.shape[1]} columns")
        print(f"\n📋 Columns: {', '.join(df.columns.tolist())}")
        
        return df
        
    except Exception as e:
        print(f"⚠️ Download from primary source failed: {e}")
        print("\n📋 Please manually download the dataset:")
        print("   1. Go to: https://www.kaggle.com/datasets/blastchar/telco-customer-churn")
        print("   2. Click 'Download' button")
        print(f"   3. Save the file as: {output_file}")
        print("\n🔄 Alternative: Using sample data for demonstration...")
        
        # Create sample data if download fails
        return create_sample_data(output_file)


def create_sample_data(output_file: Path) -> pd.DataFrame:
    """
    Create sample data if download is not possible.
    This is a simplified version for demonstration.
    """
    print("\n📊 Creating sample dataset for demonstration...")
    
    # Sample data based on the actual dataset structure
    import numpy as np
    
    np.random.seed(42)
    n_samples = 1000
    
    data = {
        'customerID': [f'C{str(i).zfill(5)}' for i in range(1, n_samples + 1)],
        'gender': np.random.choice(['Male', 'Female'], n_samples),
        'SeniorCitizen': np.random.choice([0, 1], n_samples, p=[0.83, 0.17]),
        'Partner': np.random.choice(['Yes', 'No'], n_samples, p=[0.48, 0.52]),
        'Dependents': np.random.choice(['Yes', 'No'], n_samples, p=[0.3, 0.7]),
        'tenure': np.random.randint(0, 72, n_samples),
        'PhoneService': np.random.choice(['Yes', 'No'], n_samples, p=[0.9, 0.1]),
        'MultipleLines': np.random.choice(['Yes', 'No', 'No phone service'], n_samples, p=[0.45, 0.45, 0.1]),
        'InternetService': np.random.choice(['Fiber optic', 'DSL', 'No'], n_samples, p=[0.44, 0.34, 0.22]),
        'OnlineSecurity': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.28, 0.5, 0.22]),
        'OnlineBackup': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.34, 0.44, 0.22]),
        'DeviceProtection': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.34, 0.44, 0.22]),
        'TechSupport': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.28, 0.5, 0.22]),
        'StreamingTV': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.38, 0.4, 0.22]),
        'StreamingMovies': np.random.choice(['Yes', 'No', 'No internet service'], n_samples, p=[0.38, 0.4, 0.22]),
        'Contract': np.random.choice(['Month-to-month', 'One year', 'Two year'], n_samples, p=[0.55, 0.24, 0.21]),
        'PaperlessBilling': np.random.choice(['Yes', 'No'], n_samples, p=[0.59, 0.41]),
        'PaymentMethod': np.random.choice([
            'Electronic check', 'Mailed check', 
            'Bank transfer (automatic)', 'Credit card (automatic)'
        ], n_samples, p=[0.33, 0.15, 0.22, 0.3]),
        'MonthlyCharges': np.round(np.random.uniform(20, 120, n_samples), 2),
        'TotalCharges': np.round(np.random.uniform(20, 9000, n_samples), 2),
    }
    
    # Create churn based on realistic patterns
    churn_prob = np.zeros(n_samples)
    
    # Higher churn for month-to-month contracts
    churn_prob += (np.array(data['Contract']) == 'Month-to-month') * 0.15
    
    # Lower churn for longer tenure
    churn_prob += (np.array(data['tenure']) < 12) * 0.1
    churn_prob += (np.array(data['tenure']) > 48) * -0.1
    
    # Higher churn for fiber optic
    churn_prob += (np.array(data['InternetService']) == 'Fiber optic') * 0.08
    
    # Lower churn with tech support
    churn_prob += (np.array(data['TechSupport']) == 'Yes') * -0.08
    
    # Normalize and create churn (sampled per-row from its own probability,
    # so labels actually correlate with the features above)
    churn_prob = np.clip(churn_prob + 0.2, 0, 1)
    data['Churn'] = np.where(np.random.random(n_samples) < churn_prob, 'Yes', 'No')
    
    df = pd.DataFrame(data)
    
    # Save to file
    df.to_csv(output_file, index=False)
    print(f"✅ Sample dataset created and saved to: {output_file}")
    print(f"📊 Shape: {df.shape[0]} rows × {df.shape[1]} columns")
    
    return df


def load_data(data_path: str = "data/raw/telco_customer_churn.csv") -> pd.DataFrame:
    """
    Load the dataset from local storage.
    
    Args:
        data_path: Path to the CSV file
        
    Returns:
        DataFrame with the data
    """
    path = Path(data_path)
    
    if not path.exists():
        print(f"⚠️ Data file not found at: {path}")
        print("📥 Downloading data...")
        return download_data(str(path.parent))
    
    print(f"📂 Loading data from: {path}")
    df = pd.read_csv(path)
    print(f"✅ Loaded {df.shape[0]} rows × {df.shape[1]} columns")
    
    return df


if __name__ == "__main__":
    # Download the dataset
    df = download_data()
    
    # Display basic info
    print("\n" + "=" * 60)
    print("Dataset Preview:")
    print("=" * 60)
    print(df.head())
    print("\n📊 Data Types:")
    print(df.dtypes)