"""Visualization module for Customer Churn analysis."""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import List, Optional, Tuple
import warnings

warnings.filterwarnings('ignore')

# Set style
plt.style.use('seaborn-v0_8-whitegrid')
sns.set_palette("husl")


class ChurnVisualizer:
    """Class for creating visualizations for churn analysis."""
    
    def __init__(self, df: pd.DataFrame, output_dir: str = "plots"):
        """
        Initialize the ChurnVisualizer.
        
        Args:
            df: Input DataFrame
            output_dir: Directory to save plots
        """
        self.df = df.copy()
        self.output_dir = output_dir
        
    def plot_churn_distribution(self, save: bool = True) -> plt.Figure:
        """
        Plot churn distribution pie chart.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        if 'Churn' in self.df.columns:
            churn_counts = self.df['Churn'].value_counts()
            colors = ['#2ecc71', '#e74c3c']
            
            wedges, texts, autotexts = ax.pie(
                churn_counts.values, 
                labels=churn_counts.index,
                autopct='%1.1f%%',
                colors=colors,
                explode=(0, 0.1),
                shadow=True,
                startangle=90
            )
            
            for text in texts:
                text.set_fontsize(14)
            for autotext in autotexts:
                autotext.set_fontsize(12)
                autotext.set_fontweight('bold')
        
        ax.set_title('Customer Churn Distribution', fontsize=16, fontweight='bold')
        
        if save:
            plt.savefig(f'{self.output_dir}/churn_distribution.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {self.output_dir}/churn_distribution.png")
        
        return fig
    
    def plot_churn_by_contract(self, save: bool = True) -> plt.Figure:
        """
        Plot churn rate by contract type.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if 'Contract' in self.df.columns and 'Churn' in self.df.columns:
            contract_churn = self.df.groupby('Contract')['Churn'].mean() * 100
            
            colors = ['#3498db', '#2ecc71', '#e74c3c']
            bars = ax.bar(contract_churn.index, contract_churn.values, color=colors)
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}%',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.set_xlabel('Contract Type', fontsize=12)
        ax.set_ylabel('Churn Rate (%)', fontsize=12)
        ax.set_title('Churn Rate by Contract Type', fontsize=14, fontweight='bold')
        ax.set_ylim(0, max(contract_churn.values) * 1.2)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/churn_by_contract.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {self.output_dir}/churn_by_contract.png")
        
        return fig
    
    def plot_churn_by_tenure(self, save: bool = True) -> plt.Figure:
        """
        Plot churn rate by tenure group.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if 'tenure_group' in self.df.columns and 'Churn' in self.df.columns:
            tenure_churn = self.df.groupby('tenure_group')['Churn'].mean() * 100
            
            colors = ['#e74c3c', '#f39c12', '#3498db', '#2ecc71']
            bars = ax.bar([str(x) for x in tenure_churn.index], tenure_churn.values, color=colors)
            
            for bar in bars:
                height = bar.get_height()
                ax.annotate(f'{height:.1f}%',
                           xy=(bar.get_x() + bar.get_width() / 2, height),
                           xytext=(0, 3),
                           textcoords="offset points",
                           ha='center', va='bottom', fontsize=12, fontweight='bold')
        
        ax.set_xlabel('Tenure Group', fontsize=12)
        ax.set_ylabel('Churn Rate (%)', fontsize=12)
        ax.set_title('Churn Rate by Customer Tenure', fontsize=14, fontweight='bold')
        ax.set_ylim(0, max(tenure_churn.values) * 1.2)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/churn_by_tenure.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {self.output_dir}/churn_by_tenure.png")
        
        return fig
    
    def plot_churn_by_payment_method(self, save: bool = True) -> plt.Figure:
        """
        Plot churn rate by payment method.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if 'PaymentMethod' in self.df.columns and 'Churn' in self.df.columns:
            payment_churn = self.df.groupby('PaymentMethod')['Churn'].mean() * 100
            payment_churn = payment_churn.sort_values(ascending=True)
            
            colors = plt.cm.RdYlGn_r(np.linspace(0.2, 0.8, len(payment_churn)))
            bars = ax.barh(payment_churn.index, payment_churn.values, color=colors)
            
            for bar in bars:
                width = bar.get_width()
                ax.annotate(f'{width:.1f}%',
                           xy=(width, bar.get_y() + bar.get_height() / 2),
                           xytext=(3, 0),
                           textcoords="offset points",
                           ha='left', va='center', fontsize=11, fontweight='bold')
        
        ax.set_xlabel('Churn Rate (%)', fontsize=12)
        ax.set_ylabel('Payment Method', fontsize=12)
        ax.set_title('Churn Rate by Payment Method', fontsize=14, fontweight='bold')
        ax.set_xlim(0, max(payment_churn.values) * 1.15)
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/churn_by_payment.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {self.output_dir}/churn_by_payment.png")
        
        return fig
    
    def plot_correlation_heatmap(self, save: bool = True) -> plt.Figure:
        """
        Plot correlation heatmap.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        # Select numeric columns
        numeric_df = self.df.select_dtypes(include=['int64', 'float64'])
        
        # Calculate correlation matrix
        corr_matrix = numeric_df.corr()
        
        fig, ax = plt.subplots(figsize=(14, 12))
        
        # Create heatmap
        mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        sns.heatmap(
            corr_matrix, 
            mask=mask,
            annot=True, 
            fmt='.2f', 
            cmap='RdBu_r',
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={"shrink": 0.8},
            ax=ax
        )
        
        ax.set_title('Feature Correlation Heatmap', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/correlation_heatmap.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {self.output_dir}/correlation_heatmap.png")
        
        return fig
    
    def plot_churn_by_services(self, save: bool = True) -> plt.Figure:
        """
        Plot churn rate by various services.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        service_cols = [
            'PhoneService', 'MultipleLines', 'OnlineSecurity', 
            'OnlineBackup', 'DeviceProtection', 'TechSupport',
            'StreamingTV', 'StreamingMovies'
        ]
        
        service_cols = [c for c in service_cols if c in self.df.columns]
        
        if not service_cols:
            return None
        
        fig, ax = plt.subplots(figsize=(14, 6))
        
        service_churn = {}
        for col in service_cols:
            # Get Yes/No values
            if self.df[col].dtype in ['int64', 'float64']:
                yes_rate = self.df[self.df[col] == 1]['Churn'].mean() * 100
                no_rate = self.df[self.df[col] == 0]['Churn'].mean() * 100
                service_churn[col] = {'Yes': yes_rate, 'No': no_rate}
        
        # Create grouped bar chart
        x = np.arange(len(service_churn))
        width = 0.35
        
        yes_rates = [v['Yes'] for v in service_churn.values()]
        no_rates = [v['No'] for v in service_churn.values()]
        
        bars1 = ax.bar(x - width/2, yes_rates, width, label='With Service', color='#2ecc71')
        bars2 = ax.bar(x + width/2, no_rates, width, label='Without Service', color='#e74c3c')
        
        ax.set_xlabel('Service', fontsize=12)
        ax.set_ylabel('Churn Rate (%)', fontsize=12)
        ax.set_title('Churn Rate by Service Subscription', fontsize=14, fontweight='bold')
        ax.set_xticks(x)
        ax.set_xticklabels(service_churn.keys(), rotation=45, ha='right')
        ax.legend()
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/churn_by_services.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {self.output_dir}/churn_by_services.png")
        
        return fig
    
    def plot_monthly_charges_distribution(self, save: bool = True) -> plt.Figure:
        """
        Plot distribution of monthly charges by churn status.
        
        Args:
            save: Whether to save the plot
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(12, 6))
        
        if 'MonthlyCharges' in self.df.columns and 'Churn' in self.df.columns:
            churned = self.df[self.df['Churn'] == 1]['MonthlyCharges']
            not_churned = self.df[self.df['Churn'] == 0]['MonthlyCharges']
            
            ax.hist(not_churned, bins=30, alpha=0.7, label='Not Churned', color='#2ecc71')
            ax.hist(churned, bins=30, alpha=0.7, label='Churned', color='#e74c3c')
            
            ax.axvline(not_churned.mean(), color='#27ae60', linestyle='--', linewidth=2, label=f'Not Churned Mean: ${not_churned.mean():.2f}')
            ax.axvline(churned.mean(), color='#c0392b', linestyle='--', linewidth=2, label=f'Churned Mean: ${churned.mean():.2f}')
        
        ax.set_xlabel('Monthly Charges ($)', fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title('Monthly Charges Distribution by Churn Status', fontsize=14, fontweight='bold')
        ax.legend()
        
        plt.tight_layout()
        
        if save:
            plt.savefig(f'{self.output_dir}/monthly_charges_dist.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {self.output_dir}/monthly_charges_dist.png")
        
        return fig
    
    def plot_all(self) -> List[plt.Figure]:
        """
        Generate all visualizations.
        
        Returns:
            List of matplotlib figures
        """
        import os
        os.makedirs(self.output_dir, exist_ok=True)
        
        print("\n" + "=" * 60)
        print("GENERATING VISUALIZATIONS")
        print("=" * 60)
        
        figures = []
        
        figures.append(self.plot_churn_distribution())
        figures.append(self.plot_churn_by_contract())
        figures.append(self.plot_churn_by_tenure())
        figures.append(self.plot_churn_by_payment_method())
        figures.append(self.plot_correlation_heatmap())
        figures.append(self.plot_churn_by_services())
        figures.append(self.plot_monthly_charges_distribution())
        
        print(f"\n✅ Generated {len(figures)} visualizations")
        
        return figures


def create_visualizations(df: pd.DataFrame, output_dir: str = "plots") -> List[plt.Figure]:
    """
    Create all visualizations for the churn dataset.
    
    Args:
        df: Input DataFrame
        output_dir: Directory to save plots
        
    Returns:
        List of matplotlib figures
    """
    visualizer = ChurnVisualizer(df, output_dir)
    return visualizer.plot_all()


if __name__ == "__main__":
    # Test the visualization module
    from src.data.download_data import download_data
    from src.preprocessing.clean_data import clean_data
    
    # Download and clean data
    df = download_data("data/raw")
    cleaned_df, _ = clean_data("data/raw/telco_customer_churn.csv")
    
    # Create visualizations
    create_visualizations(cleaned_df)