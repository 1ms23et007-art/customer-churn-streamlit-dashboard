"""Data cleaning and preprocessing module for Customer Churn dataset."""

import pandas as pd
import numpy as np
from typing import Tuple, Dict, List, Optional
import warnings

warnings.filterwarnings('ignore')


class DataCleaner:
    """Class for cleaning and preprocessing the churn dataset."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the DataCleaner with a DataFrame.
        
        Args:
            df: Input DataFrame to clean
        """
        self.df = df.copy()
        self.original_shape = df.shape
        self.cleaning_report = {}
        
    def get_basic_info(self) -> Dict:
        """
        Get basic information about the dataset.
        
        Returns:
            Dictionary with basic dataset info
        """
        info = {
            'shape': self.df.shape,
            'columns': self.df.columns.tolist(),
            'dtypes': self.df.dtypes.to_dict(),
            'missing_values': self.df.isnull().sum().to_dict(),
            'duplicate_rows': self.df.duplicated().sum()
        }
        return info
    
    def handle_missing_values(self, strategy: str = 'auto') -> pd.DataFrame:
        """
        Handle missing values in the dataset.
        
        Args:
            strategy: Strategy for handling missing values
                    - 'auto': Automatic based on data type
                    - 'mean': Fill numeric with mean
                    - 'median': Fill numeric with median
                    - 'mode': Fill categorical with mode
                    - 'drop': Drop rows with missing values
                    
        Returns:
            Cleaned DataFrame
        """
        print("\n" + "=" * 60)
        print("HANDLING MISSING VALUES")
        print("=" * 60)
        
        # Check for missing values
        missing = self.df.isnull().sum()
        missing = missing[missing > 0]
        
        if len(missing) > 0:
            print(f"\n📋 Found {len(missing)} columns with missing values:")
            for col, count in missing.items():
                pct = (count / len(self.df)) * 100
                print(f"   - {col}: {count} ({pct:.2f}%)")
            
            # Handle TotalCharges (often has blank strings)
            if 'TotalCharges' in self.df.columns:
                # Convert to numeric, coercing errors to NaN
                self.df['TotalCharges'] = pd.to_numeric(
                    self.df['TotalCharges'], errors='coerce'
                )
                
                # Fill with median for tenure > 0
                median_charge = self.df[self.df['tenure'] > 0]['TotalCharges'].median()
                self.df['TotalCharges'] = self.df['TotalCharges'].fillna(median_charge)
                print(f"\n✅ Filled TotalCharges missing values with median: ${median_charge:.2f}")
        else:
            print("✅ No missing values found!")
        
        self.cleaning_report['missing_values'] = 'handled'
        return self.df
    
    def convert_data_types(self) -> pd.DataFrame:
        """
        Convert data types to appropriate formats.
        
        Returns:
            DataFrame with converted types
        """
        print("\n" + "=" * 60)
        print("CONVERTING DATA TYPES")
        print("=" * 60)
        
        # Convert TotalCharges to numeric if not already
        if 'TotalCharges' in self.df.columns:
            if self.df['TotalCharges'].dtype == 'object':
                self.df['TotalCharges'] = pd.to_numeric(
                    self.df['TotalCharges'], errors='coerce'
                )
                print("✅ Converted TotalCharges to numeric")
        
        # Convert SeniorCitizen to categorical
        if 'SeniorCitizen' in self.df.columns:
            self.df['SeniorCitizen'] = self.df['SeniorCitizen'].map(
                {0: 'No', 1: 'Yes'}
            )
            print("✅ Converted SeniorCitizen to Yes/No")
        
        self.cleaning_report['data_types'] = 'converted'
        return self.df
    
    def encode_categorical_variables(self) -> Tuple[pd.DataFrame, Dict]:
        """
        Encode categorical variables for machine learning.
        
        Returns:
            Tuple of (encoded DataFrame, encoding mappings)
        """
        print("\n" + "=" * 60)
        print("ENCODING CATEGORICAL VARIABLES")
        print("=" * 60)
        
        encodings = {}
        df_encoded = self.df.copy()
        
        # Binary columns that need simple Yes/No encoding
        binary_columns = [
            'Partner', 'Dependents', 'PhoneService', 'PaperlessBilling',
            'OnlineSecurity', 'OnlineBackup', 'DeviceProtection', 
            'TechSupport', 'StreamingTV', 'StreamingMovies'
        ]
        
        for col in binary_columns:
            if col in df_encoded.columns:
                # Map Yes/No to 1/0
                df_encoded[col] = df_encoded[col].map(
                    {'Yes': 1, 'No': 0, 'No phone service': 0, 'No internet service': 0}
                )
                encodings[col] = {'Yes': 1, 'No': 0}
        
        # Gender encoding
        if 'gender' in df_encoded.columns:
            df_encoded['gender'] = df_encoded['gender'].map({'Male': 1, 'Female': 0})
            encodings['gender'] = {'Male': 1, 'Female': 0}
        
        # Internet Service encoding
        if 'InternetService' in df_encoded.columns:
            internet_map = {'Fiber optic': 2, 'DSL': 1, 'No': 0}
            df_encoded['InternetService'] = df_encoded['InternetService'].map(internet_map)
            encodings['InternetService'] = internet_map
        
        # Contract type encoding
        if 'Contract' in df_encoded.columns:
            contract_map = {'Month-to-month': 0, 'One year': 1, 'Two year': 2}
            df_encoded['Contract'] = df_encoded['Contract'].map(contract_map)
            encodings['Contract'] = contract_map
        
        # Payment Method encoding
        if 'PaymentMethod' in df_encoded.columns:
            payment_map = {
                'Electronic check': 0,
                'Mailed check': 1,
                'Bank transfer (automatic)': 2,
                'Credit card (automatic)': 3
            }
            df_encoded['PaymentMethod'] = df_encoded['PaymentMethod'].map(payment_map)
            encodings['PaymentMethod'] = payment_map
        
        # Multiple Lines encoding
        if 'MultipleLines' in df_encoded.columns:
            ml_map = {'No': 0, 'Yes': 1, 'No phone service': 0}
            df_encoded['MultipleLines'] = df_encoded['MultipleLines'].map(ml_map)
            encodings['MultipleLines'] = ml_map
        
        # Target variable encoding
        if 'Churn' in df_encoded.columns:
            df_encoded['Churn'] = df_encoded['Churn'].map({'Yes': 1, 'No': 0})
            encodings['Churn'] = {'Yes': 1, 'No': 0}
        
        print("✅ Encoded all categorical variables")
        for col, mapping in encodings.items():
            print(f"   - {col}: {mapping}")
        
        self.cleaning_report['encoding'] = encodings
        return df_encoded, encodings
    
    def create_features(self) -> pd.DataFrame:
        """
        Create additional features for analysis.
        
        Returns:
            DataFrame with new features
        """
        print("\n" + "=" * 60)
        print("CREATING FEATURES")
        print("=" * 60)
        
        # Tenure groups
        if 'tenure' in self.df.columns:
            tenure_bins = [0, 12, 24, 48, 72]
            tenure_labels = ['0-12 months', '12-24 months', '24-48 months', '48+ months']
            self.df['tenure_group'] = pd.cut(
                self.df['tenure'], 
                bins=tenure_bins, 
                labels=tenure_labels
            )
            print("✅ Created tenure_group feature")
        
        # Average monthly charges
        if 'tenure' in self.df.columns and 'TotalCharges' in self.df.columns:
            self.df['avg_charges'] = self.df['TotalCharges'] / (self.df['tenure'] + 1)
            print("✅ Created avg_charges feature (TotalCharges / tenure)")
        
        # Charge difference (monthly vs average)
        if 'MonthlyCharges' in self.df.columns and 'avg_charges' in self.df.columns:
            self.df['charge_diff'] = self.df['MonthlyCharges'] - self.df['avg_charges']
            print("✅ Created charge_diff feature")
        
        # Service count
        service_cols = [
            'PhoneService', 'MultipleLines', 'OnlineSecurity', 
            'OnlineBackup', 'DeviceProtection', 'TechSupport',
            'StreamingTV', 'StreamingMovies'
        ]
        
        if all(col in self.df.columns for col in service_cols):
            # Count services (need to handle Yes/No first)
            service_df = self.df[service_cols].copy()
            for col in service_cols:
                service_df[col] = service_df[col].map(
                    {'Yes': 1, 'No': 0, 'No phone service': 0, 'No internet service': 0}
                )
            
            self.df['total_services'] = service_df.sum(axis=1)
            print("✅ Created total_services feature")
        
        self.cleaning_report['features'] = 'created'
        return self.df
    
    def remove_outliers(self, columns: List[str], method: str = 'iqr') -> pd.DataFrame:
        """
        Remove outliers from specified columns.
        
        Args:
            columns: List of columns to check for outliers
            method: Method to use ('iqr' or 'zscore')
            
        Returns:
            DataFrame with outliers handled
        """
        print("\n" + "=" * 60)
        print("REMOVING OUTLIERS")
        print("=" * 60)
        
        initial_rows = len(self.df)
        
        for col in columns:
            if col not in self.df.columns:
                continue
                
            if self.df[col].dtype in ['int64', 'float64']:
                if method == 'iqr':
                    Q1 = self.df[col].quantile(0.25)
                    Q3 = self.df[col].quantile(0.75)
                    IQR = Q3 - Q1
                    lower = Q1 - 1.5 * IQR
                    upper = Q3 + 1.5 * IQR
                    
                    before = len(self.df)
                    self.df = self.df[(self.df[col] >= lower) & (self.df[col] <= upper)]
                    removed = before - len(self.df)
                    
                    if removed > 0:
                        print(f"   - {col}: Removed {removed} outliers")
        
        removed_rows = initial_rows - len(self.df)
        print(f"✅ Total rows removed: {removed_rows}")
        
        self.cleaning_report['outliers'] = f'removed {removed_rows} rows'
        return self.df
    
    def get_cleaning_report(self) -> Dict:
        """
        Get a summary report of all cleaning operations.
        
        Returns:
            Dictionary with cleaning summary
        """
        return {
            'original_shape': self.original_shape,
            'final_shape': self.df.shape,
            'rows_removed': self.original_shape[0] - self.df.shape[0],
            'operations': self.cleaning_report
        }


def clean_data(input_path: str, output_path: Optional[str] = None) -> Tuple[pd.DataFrame, Dict]:
    """
    Main function to clean and preprocess the data.
    
    Args:
        input_path: Path to input CSV file
        output_path: Path to save cleaned CSV (optional)
        
    Returns:
        Tuple of (cleaned DataFrame, cleaning report)
    """
    print("\n" + "=" * 60)
    print("STARTING DATA CLEANING PROCESS")
    print("=" * 60)
    
    # Load data
    print(f"\n📂 Loading data from: {input_path}")
    df = pd.read_csv(input_path)
    print(f"📊 Initial shape: {df.shape}")
    
    # Initialize cleaner
    cleaner = DataCleaner(df)
    
    # Step 1: Handle missing values
    df = cleaner.handle_missing_values()
    
    # Step 2: Convert data types
    df = cleaner.convert_data_types()
    
    # Step 3: Create features
    df = cleaner.create_features()
    
    # Step 4: Encode categorical variables
    df_encoded, encodings = cleaner.encode_categorical_variables()
    
    # Get report
    report = cleaner.get_cleaning_report()
    report['encodings'] = encodings
    
    # Save cleaned data if output path provided
    if output_path:
        df_encoded.to_csv(output_path, index=False)
        print(f"\n✅ Saved cleaned data to: {output_path}")
    
    print("\n" + "=" * 60)
    print("DATA CLEANING COMPLETE!")
    print("=" * 60)
    print(f"📊 Original shape: {report['original_shape']}")
    print(f"📊 Final shape: {report['final_shape']}")
    print(f"🗑️ Rows removed: {report['rows_removed']}")
    
    return df_encoded, report


if __name__ == "__main__":
    # Test the cleaning module
    from src.data.download_data import download_data
    
    # Download data
    df = download_data("data/raw")
    
    # Clean data
    cleaned_df, report = clean_data("data/raw/telco_customer_churn.csv", "data/processed/cleaned_data.csv")
    
    print("\n📋 Cleaning Report:")
    print(report)