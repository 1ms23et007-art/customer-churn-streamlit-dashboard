"""Main execution script for Customer Churn Prediction project."""

import os
import sys
import argparse
from pathlib import Path

# Add project root to path
project_root = Path(__file__).parent
sys.path.insert(0, str(project_root))

from src.data.download_data import download_data, load_data
from src.preprocessing.clean_data import clean_data
from src.analysis.eda import perform_eda
from src.visualization.plots import create_visualizations
from src.models.train_model import train_models


def setup_directories():
    """Create necessary directories."""
    directories = [
        'data/raw',
        'data/processed',
        'plots',
        'models',
        'reports'
    ]
    
    for directory in directories:
        os.makedirs(directory, exist_ok=True)
        print(f"📁 Created directory: {directory}")


def step_1_download_data():
    """Step 1: Download the dataset."""
    print("\n" + "=" * 60)
    print("STEP 1: DOWNLOADING DATA")
    print("=" * 60)
    
    data_path = "data/raw/telco_customer_churn.csv"
    
    if os.path.exists(data_path):
        print(f"✅ Data already exists at: {data_path}")
        print("📂 Loading existing data...")
        df = load_data(data_path)
    else:
        print("📥 Downloading new data...")
        df = download_data("data/raw")
    
    return df


def step_2_clean_data(df):
    """Step 2: Clean and preprocess the data."""
    print("\n" + "=" * 60)
    print("STEP 2: DATA CLEANING & PREPROCESSING")
    print("=" * 60)
    
    input_path = "data/raw/telco_customer_churn.csv"
    output_path = "data/processed/cleaned_data.csv"
    
    cleaned_df, report = clean_data(input_path, output_path)
    
    print("\n📋 Cleaning Report:")
    print(f"   - Original shape: {report['original_shape']}")
    print(f"   - Final shape: {report['final_shape']}")
    print(f"   - Rows removed: {report['rows_removed']}")
    
    return cleaned_df


def step_3_eda(df):
    """Step 3: Perform Exploratory Data Analysis."""
    print("\n" + "=" * 60)
    print("STEP 3: EXPLORATORY DATA ANALYSIS")
    print("=" * 60)
    
    results = perform_eda(df, output_dir="plots")
    
    print("\n💡 Key Insights Generated:")
    for i, insight in enumerate(results['insights'], 1):
        print(f"   {i}. {insight}")
    
    return results


def step_4_visualizations(df):
    """Step 4: Create visualizations."""
    print("\n" + "=" * 60)
    print("STEP 4: CREATING VISUALIZATIONS")
    print("=" * 60)
    
    figures = create_visualizations(df, output_dir="plots")
    
    print(f"\n✅ Created {len(figures)} visualizations in 'plots/' directory")
    
    return figures


def step_5_train_models(df):
    """Step 5: Train machine learning models."""
    print("\n" + "=" * 60)
    print("STEP 5: MODEL TRAINING")
    print("=" * 60)
    
    results = train_models(df, target_col='Churn', output_dir="plots")
    
    print("\n🏆 Model Training Complete!")
    print(f"   Best Model: {results['best_model']}")
    print(f"   Best ROC-AUC: {results['best_score']:.4f}")
    
    return results


def run_full_pipeline():
    """Run the complete project pipeline."""
    print("\n" + "=" * 60)
    print("🚀 CUSTOMER CHURN PREDICTION PROJECT")
    print("=" * 60)
    print("Starting full pipeline...")
    
    # Setup directories
    print("\n📁 Setting up directories...")
    setup_directories()
    
    # Step 1: Download data
    df = step_1_download_data()
    
    # Step 2: Clean data
    cleaned_df = step_2_clean_data(df)
    
    # Step 3: EDA
    eda_results = step_3_eda(cleaned_df)
    
    # Step 4: Visualizations
    figures = step_4_visualizations(cleaned_df)
    
    # Step 5: Train models
    model_results = step_5_train_models(cleaned_df)
    
    # Final summary
    print("\n" + "=" * 60)
    print("📊 PROJECT COMPLETE!")
    print("=" * 60)
    print("\n📁 Output Files:")
    print("   - data/processed/cleaned_data.csv")
    print("   - plots/*.png (various visualizations)")
    print("   - models/*.pkl (trained models)")
    print("\n📈 Next Steps:")
    print("   1. Review visualizations in 'plots/' directory")
    print("   2. Check model performance in terminal output")
    print("   3. Explore the data in Jupyter notebook")
    print("   4. Try different model configurations")
    
    return {
        'data': cleaned_df,
        'eda': eda_results,
        'models': model_results
    }


def run_specific_step(step):
    """Run a specific step of the pipeline."""
    if step == 1:
        step_1_download_data()
    elif step == 2:
        df = load_data("data/raw/telco_customer_churn.csv")
        step_2_clean_data(df)
    elif step == 3:
        df = load_data("data/processed/cleaned_data.csv")
        step_3_eda(df)
    elif step == 4:
        df = load_data("data/processed/cleaned_data.csv")
        step_4_visualizations(df)
    elif step == 5:
        df = load_data("data/processed/cleaned_data.csv")
        step_5_train_models(df)
    else:
        print(f"⚠️ Invalid step: {step}")


def main():
    """Main function with argument parsing."""
    parser = argparse.ArgumentParser(
        description='Customer Churn Prediction Project'
    )
    
    parser.add_argument(
        '--step', 
        type=int, 
        choices=[1, 2, 3, 4, 5],
        help='Run a specific step (1-5)'
    )
    parser.add_argument(
        '--all', 
        action='store_true',
        help='Run the full pipeline'
    )
    
    args = parser.parse_args()
    
    if args.all:
        run_full_pipeline()
    elif args.step:
        run_specific_step(args.step)
    else:
        # Default: run full pipeline
        run_full_pipeline()


if __name__ == "__main__":
    main()