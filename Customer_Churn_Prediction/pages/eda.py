import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, List, Tuple, Optional
import warnings

warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class EDAAnalyzer:
    """Class for performing Exploratory Data Analysis."""
    
    def __init__(self, df: pd.DataFrame):
        """
        Initialize the EDAAnalyzer with a DataFrame.
        
        Args:
            df: Input DataFrame for analysis
        """
        self.df = df.copy()
        self.figures = []
        
    def get_summary_statistics(self) -> Dict:
        """
        Get summary statistics of the dataset.
        
        Returns:
            Dictionary with summary statistics
        """
        print("\n" + "=" * 60)
        print("SUMMARY STATISTICS")
        print("=" * 60)
        
        summary = {
            'shape': self.df.shape,
            'numeric_summary': self.df.describe().to_dict(),
            'categorical_summary': {},
            'missing_values': self.df.isnull().sum().to_dict()
        }
        
        # Categorical columns summary
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
        for col in cat_cols:
            summary['categorical_summary'][col] = {
                'unique_values': self.df[col].nunique(),
                'value_counts': self.df[col].value_counts().to_dict()
            }
        
        print(f"\n📊 Dataset Shape: {self.df.shape[0]} rows × {self.df.shape[1]} columns")
        print(f"\n📈 Numeric Columns: {len(self.df.select_dtypes(include=['int64', 'float64']).columns)}")
        print(f"📁 Categorical Columns: {len(cat_cols)}")
        
        return summary
    
    def analyze_churn_distribution(self) -> Dict:
        """
        Analyze the target variable (Churn) distribution.
        
        Returns:
            Dictionary with churn analysis
        """
        print("\n" + "=" * 60)
        print("CHURN DISTRIBUTION ANALYSIS")
        print("=" * 60)
        
        if 'Churn' not in self.df.columns:
            print("⚠️ Churn column not found!")
            return {}
        
        churn_counts = self.df['Churn'].value_counts()
        churn_pct = self.df['Churn'].value_counts(normalize=True) * 100
        
        analysis = {
            'churn_counts': churn_counts.to_dict(),
            'churn_percentage': churn_pct.to_dict(),
            'churn_rate': float(churn_pct.get('Yes', churn_pct.get(1, 0)))
        }
        
        print(f"\n📊 Churn Distribution:")
        for label, count in churn_counts.items():
            pct = churn_pct[label]
            print(f"   - {label}: {count} ({pct:.2f}%)")
        
        return analysis
    
    def analyze_numeric_features(self) -> pd.DataFrame:
        """
        Analyze numeric features and their relationship with churn.
        
        Returns:
            DataFrame with numeric feature analysis
        """
        print("\n" + "=" * 60)
        print("NUMERIC FEATURES ANALYSIS")
        print("=" * 60)
        
        numeric_cols = self.df.select_dtypes(include=['int64', 'float64']).columns
        numeric_cols = [c for c in numeric_cols if c != 'customerID']
        
        analysis_results = []
        
        for col in numeric_cols:
            stats = {
                'feature': col,
                'mean': self.df[col].mean(),
                'median': self.df[col].median(),
                'std': self.df[col].std(),
                'min': self.df[col].min(),
                'max': self.df[col].max()
            }
            
            # Compare churned vs non-churned
            if 'Churn' in self.df.columns:
                churned = self.df[self.df['Churn'] == 1][col]
                not_churned = self.df[self.df['Churn'] == 0][col]
                
                stats['churned_mean'] = churned.mean()
                stats['not_churned_mean'] = not_churned.mean()
                stats['difference'] = churned.mean() - not_churned.mean()
            
            analysis_results.append(stats)
        
        analysis_df = pd.DataFrame(analysis_results)
        print(f"\n📊 Analyzed {len(numeric_cols)} numeric features")
        
        return analysis_df
    
    def analyze_categorical_features(self) -> Dict:
        """
        Analyze categorical features and their relationship with churn.
        
        Returns:
            Dictionary with categorical feature analysis
        """
        print("\n" + "=" * 60)
        print("CATEGORICAL FEATURES ANALYSIS")
        print("=" * 60)
        
        cat_cols = self.df.select_dtypes(include=['object', 'category']).columns
        cat_cols = [c for c in cat_cols if c not in ['customerID', 'Churn']]
        
        analysis = {}
        
        for col in cat_cols:
            # Calculate churn rate by category
            churn_by_cat = self.df.groupby(col)['Churn'].mean() * 100
            
            analysis[col] = {
                'unique_values': self.df[col].nunique(),
                'churn_rates': churn_by_cat.to_dict()
            }
            
            print(f"\n📊 {col}:")
            for cat, rate in churn_by_cat.items():
                print(f"   - {cat}: {rate:.2f}% churn")
        
        return analysis
    
    def analyze_correlations(self, target: str = 'Churn') -> pd.DataFrame:
        """
        Analyze correlations between features and target.
        
        Args:
            target: Target column name
            
        Returns:
            DataFrame with correlation values
        """
        print("\n" + "=" * 60)
        print("CORRELATION ANALYSIS")
        print("=" * 60)
        
        # Select numeric columns
        numeric_df = self.df.select_dtypes(include=['int64', 'float64'])
        
        # Calculate correlations
        correlations = numeric_df.corr()[target].sort_values(ascending=False)
        
        print(f"\n📈 Top Correlations with {target}:")
        for col, corr in correlations.items():
            if col != target:
                print(f"   - {col}: {corr:.4f}")
        
        return correlations.to_frame()
    
    def generate_insights(self) -> List[str]:
        """
        Generate key insights from the analysis.
        
        Returns:
            List of insight strings
        """
        insights = []
        
        # Churn rate insight
        if 'Churn' in self.df.columns:
            churn_rate = (self.df['Churn'].sum() / len(self.df)) * 100
            insights.append(f"Overall churn rate: {churn_rate:.2f}%")
        
        # Tenure analysis
        if 'tenure' in self.df.columns:
            new_customers = self.df[self.df['tenure'] <= 12]
            new_churn = new_customers['Churn'].mean() * 100 if 'Churn' in self.df.columns else 0
            
            old_customers = self.df[self.df['tenure'] > 48]
            old_churn = old_customers['Churn'].mean() * 100 if 'Churn' in self.df.columns else 0
            
            insights.append(f"New customers (<=12 months) churn rate: {new_churn:.2f}%")
            insights.append(f"Long-term customers (>48 months) churn rate: {old_churn:.2f}%")
        
        # Contract analysis
        if 'Contract' in self.df.columns:
            contract_churn = self.df.groupby('Contract')['Churn'].mean() * 100
            max_contract = contract_churn.idxmax()
            insights.append(f"Highest churn contract type: {max_contract} ({contract_churn[max_contract]:.2f}%)")
        
        # Monthly charges analysis
        if 'MonthlyCharges' in self.df.columns and 'Churn' in self.df.columns:
            high_charge = self.df[self.df['MonthlyCharges'] > self.df['MonthlyCharges'].median()]
            low_charge = self.df[self.df['MonthlyCharges'] <= self.df['MonthlyCharges'].median()]
            
            insights.append(f"High monthly charges churn: {high_charge['Churn'].mean()*100:.2f}%")
            insights.append(f"Low monthly charges churn: {low_charge['Churn'].mean()*100:.2f}%")
        
        return insights


def perform_eda(df: pd.DataFrame, output_dir: str = "plots") -> Dict:
    """
    Perform complete EDA on the dataset.
    
    Args:
        df: Input DataFrame
        output_dir: Directory to save plots
        
    Returns:
        Dictionary with all analysis results
    """
    print("\n" + "=" * 60)
    print("STARTING EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    # Initialize analyzer
    analyzer = EDAAnalyzer(df)
    
    # Perform analyses
    results = {
        'summary': analyzer.get_summary_statistics(),
        'churn_distribution': analyzer.analyze_churn_distribution(),
        'numeric_analysis': analyzer.analyze_numeric_features(),
        'categorical_analysis': analyzer.analyze_categorical_features(),
        'correlations': analyzer.analyze_correlations(),
        'insights': analyzer.generate_insights()
    }
    
    print("\n" + "=" * 60)
    print("KEY INSIGHTS")
    print("=" * 60)
    for insight in results['insights']:
        print(f"💡 {insight}")
    
    return results


if __name__ == "__main__":
    # Test the EDA module
    from src.data.download_data import download_data
    from src.preprocessing.clean_data import clean_data
    
    # Download and clean data
    df = download_data("data/raw")
    cleaned_df, _ = clean_data("data/raw/telco_customer_churn.csv")
    
    # Perform EDA
    results = perform_eda(cleaned_df)
    
