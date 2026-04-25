"""Machine Learning model training module for Customer Churn prediction."""

import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split, cross_val_score, GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    roc_auc_score, confusion_matrix, classification_report,
    roc_curve
)
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Dict, Tuple, Optional, List
import warnings
import joblib
import os

warnings.filterwarnings('ignore')


class ChurnModelTrainer:
    """Class for training and evaluating churn prediction models."""
    
    def __init__(self, df: pd.DataFrame, target_col: str = 'Churn'):
        """
        Initialize the ChurnModelTrainer.
        
        Args:
            df: Input DataFrame with features and target
            target_col: Name of the target column
        """
        self.df = df.copy()
        self.target_col = target_col
        self.models = {}
        self.results = {}
        self.best_model = None
        self.best_score = 0
        
    def prepare_data(self, test_size: float = 0.2, random_state: int = 42) -> Tuple:
        """
        Prepare data for training.
        
        Args:
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        print("\n" + "=" * 60)
        print("PREPARING DATA FOR TRAINING")
        print("=" * 60)
        
        # Remove non-feature columns
        exclude_cols = ['customerID', 'tenure_group']
        feature_cols = [c for c in self.df.columns if c not in exclude_cols + [self.target_col]]
        
        # Select only numeric columns for features
        X = self.df[feature_cols].select_dtypes(include=['int64', 'float64'])
        y = self.df[self.target_col]
        
        # Handle any remaining NaN values
        X = X.fillna(X.median())
        
        print(f"📊 Features shape: {X.shape}")
        print(f"📊 Target shape: {y.shape}")
        print(f"📊 Target distribution: {y.value_counts().to_dict()}")
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state, stratify=y
        )
        
        print(f"\n✅ Training set: {X_train.shape[0]} samples")
        print(f"✅ Test set: {X_test.shape[0]} samples")
        
        # Save feature columns to a file for later use
        feature_columns_path = "models/feature_columns.pkl"
        joblib.dump(X.columns, feature_columns_path)
        print(f"✅ Feature columns saved to {feature_columns_path}")
        
        return X_train, X_test, y_train, y_test
    
    def train_logistic_regression(self, X_train, X_test, y_train, y_test) -> Dict:
        """
        Train Logistic Regression model.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test splits
            
        Returns:
            Dictionary with model results
        """
        print("\n" + "-" * 40)
        print("Training Logistic Regression...")
        
        model = LogisticRegression(
            max_iter=1000,
            random_state=42,
            class_weight='balanced'
        )
        
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        
        results = {
            'model': model,
            'predictions': y_pred,
            'probabilities': y_prob,
            'cv_scores': cv_scores,
            'metrics': self._calculate_metrics(y_test, y_pred, y_prob)
        }
        
        print(f"   CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        return results
    
    def train_decision_tree(self, X_train, X_test, y_train, y_test) -> Dict:
        """
        Train Decision Tree model.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test splits
            
        Returns:
            Dictionary with model results
        """
        print("\n" + "-" * 40)
        print("Training Decision Tree...")
        
        model = DecisionTreeClassifier(
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced'
        )
        
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        
        results = {
            'model': model,
            'predictions': y_pred,
            'probabilities': y_prob,
            'cv_scores': cv_scores,
            'metrics': self._calculate_metrics(y_test, y_pred, y_prob)
        }
        
        print(f"   CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        return results
    
    def train_random_forest(self, X_train, X_test, y_train, y_test) -> Dict:
        """
        Train Random Forest model.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test splits
            
        Returns:
            Dictionary with model results
        """
        print("\n" + "-" * 40)
        print("Training Random Forest...")
        
        model = RandomForestClassifier(
            n_estimators=100,
            max_depth=10,
            min_samples_split=5,
            min_samples_leaf=2,
            random_state=42,
            class_weight='balanced',
            n_jobs=-1
        )
        
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        
        results = {
            'model': model,
            'predictions': y_pred,
            'probabilities': y_prob,
            'cv_scores': cv_scores,
            'metrics': self._calculate_metrics(y_test, y_pred, y_prob)
        }
        
        print(f"   CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        return results
    
    def train_gradient_boosting(self, X_train, X_test, y_train, y_test) -> Dict:
        """
        Train Gradient Boosting model.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test splits
            
        Returns:
            Dictionary with model results
        """
        print("\n" + "-" * 40)
        print("Training Gradient Boosting...")
        
        model = GradientBoostingClassifier(
            n_estimators=100,
            max_depth=5,
            learning_rate=0.1,
            random_state=42
        )
        
        model.fit(X_train, y_train)
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]
        
        # Cross-validation
        cv_scores = cross_val_score(model, X_train, y_train, cv=5, scoring='roc_auc')
        
        results = {
            'model': model,
            'predictions': y_pred,
            'probabilities': y_prob,
            'cv_scores': cv_scores,
            'metrics': self._calculate_metrics(y_test, y_pred, y_prob)
        }
        
        print(f"   CV ROC-AUC: {cv_scores.mean():.4f} (+/- {cv_scores.std()*2:.4f})")
        
        return results
    
    def _calculate_metrics(self, y_true, y_pred, y_prob) -> Dict:
        """
        Calculate evaluation metrics.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            y_prob: Predicted probabilities
            
        Returns:
            Dictionary with metrics
        """
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred),
            'recall': recall_score(y_true, y_pred),
            'f1': f1_score(y_true, y_pred),
            'roc_auc': roc_auc_score(y_true, y_prob),
            'confusion_matrix': confusion_matrix(y_true, y_pred).tolist()
        }
        
        return metrics
    
    def train_all_models(self, X_train, X_test, y_train, y_test) -> Dict:
        """
        Train all models and compare results.
        
        Args:
            X_train, X_test, y_train, y_test: Train/test splits
            
        Returns:
            Dictionary with all model results
        """
        print("\n" + "=" * 60)
        print("TRAINING ALL MODELS")
        print("=" * 60)
        
        # Train all models
        self.models['Logistic Regression'] = self.train_logistic_regression(
            X_train, X_test, y_train, y_test
        )
        self.models['Decision Tree'] = self.train_decision_tree(
            X_train, X_test, y_train, y_test
        )
        self.models['Random Forest'] = self.train_random_forest(
            X_train, X_test, y_train, y_test
        )
        self.models['Gradient Boosting'] = self.train_gradient_boosting(
            X_train, X_test, y_train, y_test
        )
        
        # Find best model
        for name, result in self.models.items():
            if result['metrics']['roc_auc'] > self.best_score:
                self.best_score = result['metrics']['roc_auc']
                self.best_model = name
        
        print("\n" + "=" * 60)
        print("MODEL COMPARISON")
        print("=" * 60)
        
        # Create comparison table
        comparison_data = []
        for name, result in self.models.items():
            metrics = result['metrics']
            comparison_data.append({
                'Model': name,
                'Accuracy': f"{metrics['accuracy']:.4f}",
                'Precision': f"{metrics['precision']:.4f}",
                'Recall': f"{metrics['recall']:.4f}",
                'F1-Score': f"{metrics['f1']:.4f}",
                'ROC-AUC': f"{metrics['roc_auc']:.4f}"
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        print(comparison_df.to_string(index=False))
        
        print(f"\n🏆 Best Model: {self.best_model} (ROC-AUC: {self.best_score:.4f})")
        
        return self.models
    
    def get_feature_importance(self, model_name: str = 'Random Forest') -> pd.DataFrame:
        """
        Get feature importance from a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            DataFrame with feature importances
        """
        if model_name not in self.models:
            print(f"⚠️ Model {model_name} not found!")
            return None
        
        model = self.models[model_name]['model']
        
        if hasattr(model, 'feature_importances_'):
            # Get feature names (exclude target)
            feature_cols = [c for c in self.df.columns if c not in ['customerID', 'tenure_group', self.target_col]]
            feature_cols = [c for c in feature_cols if self.df[c].dtype in ['int64', 'float64']]
            
            importance = pd.DataFrame({
                'Feature': feature_cols,
                'Importance': model.feature_importances_
            }).sort_values('Importance', ascending=False)
            
            return importance
        
        return None
    
    def plot_model_comparison(self, save: bool = True, output_dir: str = "plots") -> plt.Figure:
        """
        Plot model comparison metrics.
        
        Args:
            save: Whether to save the plot
            output_dir: Directory to save plots
            
        Returns:
            Matplotlib figure
        """
        metrics = ['accuracy', 'precision', 'recall', 'f1', 'roc_auc']
        model_names = list(self.models.keys())
        
        data = []
        for name in model_names:
            for metric in metrics:
                data.append({
                    'Model': name,
                    'Metric': metric,
                    'Value': self.models[name]['metrics'][metric]
                })
        
        df = pd.DataFrame(data)
        
        fig, ax = plt.subplots(figsize=(12, 6))
        
        sns.barplot(x='Metric', y='Value', hue='Model', data=df, ax=ax)
        
        ax.set_xlabel('Metric', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title('Model Comparison - All Metrics', fontsize=14, fontweight='bold')
        ax.set_ylim(0, 1)
        ax.legend(title='Model', loc='lower right')
        
        plt.tight_layout()
        
        if save:
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(f'{output_dir}/model_comparison.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {output_dir}/model_comparison.png")
        
        return fig
    
    def plot_confusion_matrix(self, model_name: str, save: bool = True, output_dir: str = "plots") -> plt.Figure:
        """
        Plot confusion matrix for a model.
        
        Args:
            model_name: Name of the model
            save: Whether to save the plot
            output_dir: Directory to save plots
            
        Returns:
            Matplotlib figure
        """
        if model_name not in self.models:
            print(f"⚠️ Model {model_name} not found!")
            return None
        
        cm = np.array(self.models[model_name]['metrics']['confusion_matrix'])
        
        fig, ax = plt.subplots(figsize=(8, 6))
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', ax=ax,
                   xticklabels=['Not Churned', 'Churned'],
                   yticklabels=['Not Churned', 'Churned'])
        
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_title(f'Confusion Matrix - {model_name}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        
        if save:
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(f'{output_dir}/confusion_matrix_{model_name.replace(" ", "_")}.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {output_dir}/confusion_matrix_{model_name.replace(' ', '_')}.png")
        
        return fig
    
    def plot_roc_curves(self, save: bool = True, output_dir: str = "plots") -> plt.Figure:
        """
        Plot ROC curves for all models.
        
        Args:
            save: Whether to save the plot
            output_dir: Directory to save plots
            
        Returns:
            Matplotlib figure
        """
        fig, ax = plt.subplots(figsize=(10, 8))
        
        colors = ['#e74c3c', '#3498db', '#2ecc71', '#9b59b6']
        
        for idx, (name, result) in enumerate(self.models.items()):
            y_prob = result['probabilities']
            roc_auc = result['metrics']['roc_auc']
            
            # We need y_test - need to store it
            ax.plot([], [], color=colors[idx], label=f'{name} (AUC = {roc_auc:.4f})')
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
        ax.plot([0, 1], [0, 1], 'k--', label='Random Classifier')
        ax.legend(loc='lower right')
        
        plt.tight_layout()
        
        if save:
            os.makedirs(output_dir, exist_ok=True)
            plt.savefig(f'{output_dir}/roc_curves.png', dpi=150, bbox_inches='tight')
            print(f"✅ Saved: {output_dir}/roc_curves.png")
        
        return fig
    
    def save_best_model(self, output_path: str = "models") -> None:
        """
        Save the best model to disk.
        
        Args:
            output_path: Directory to save the model
        """
        if self.best_model is None:
            print("⚠️ No model trained yet!")
            return
        
        os.makedirs(output_path, exist_ok=True)
        model_path = os.path.join(output_path, f'{self.best_model.replace(" ", "_")}_model.pkl')
        
        joblib.dump(self.models[self.best_model]['model'], model_path)
        print(f"✅ Saved best model to: {model_path}")


def train_models(df: pd.DataFrame, target_col: str = 'Churn', output_dir: str = "plots") -> Dict:
    """
    Train all models and return results.
    
    Args:
        df: Input DataFrame
        target_col: Name of target column
        output_dir: Directory to save plots
        
    Returns:
        Dictionary with all results
    """
    # Initialize trainer
    trainer = ChurnModelTrainer(df, target_col)
    
    # Prepare data
    X_train, X_test, y_train, y_test = trainer.prepare_data()
    
    # Store test labels for ROC curves
    trainer.y_test = y_test
    
    # Train all models
    results = trainer.train_all_models(X_train, X_test, y_train, y_test)
    
    # Create visualizations
    trainer.plot_model_comparison(save=True, output_dir=output_dir)
    trainer.plot_roc_curves(save=True, output_dir=output_dir)
    
    # Get feature importance
    importance = trainer.get_feature_importance('Random Forest')
    if importance is not None:
        print("\n📊 Top 10 Important Features:")
        print(importance.head(10).to_string(index=False))
    
    return {
        'models': trainer.models,
        'best_model': trainer.best_model,
        'best_score': trainer.best_score,
        'feature_importance': importance
    }


if __name__ == "__main__":
    # Test the model training module
    from src.data.download_data import download_data
    from src.preprocessing.clean_data import clean_data
    
    # Download and clean data
    df = download_data("data/raw")
    cleaned_df, _ = clean_data("data/raw/telco_customer_churn.csv")
    
    # Train models
    results = train_models(cleaned_df)