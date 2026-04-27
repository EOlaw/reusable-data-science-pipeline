"""
Model Comparison Module
=======================

This module provides the ModelComparison class for comparing multiple
machine learning models and ranking them based on performance metrics.

Classes:
    ModelComparison: Main class for model comparison operations
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Any, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import cross_val_score
import warnings
warnings.filterwarnings('ignore')


class ModelComparison:
    """
    A class for comparing and ranking machine learning models.
    
    This class provides methods to compare multiple models based on
    various metrics and generate comparison visualizations.
    
    Attributes:
        task_type (str): 'classification' or 'regression'
        models (Dict): Dictionary of models to compare
        results (Dict): Comparison results
        ranking (pd.DataFrame): Model rankings
        
    Example:
        >>> comparer = ModelComparison(task_type='classification')
        >>> comparer.add_models({'rf': rf_model, 'xgb': xgb_model})
        >>> comparer.compare(X_test, y_test)
        >>> comparer.plot_comparison()
    """
    
    def __init__(self, task_type: str = 'classification'):
        """
        Initialize the ModelComparison.
        
        Args:
            task_type: Type of ML task ('classification' or 'regression')
        """
        if task_type not in ['classification', 'regression']:
            raise ValueError("task_type must be 'classification' or 'regression'")
        
        self.task_type = task_type
        self.models: Dict[str, Any] = {}
        self.results: Dict[str, Dict] = {}
        self.ranking: Optional[pd.DataFrame] = None
        self._primary_metric: str = 'accuracy' if task_type == 'classification' else 'rmse'
    
    def add_model(self, name: str, model: Any) -> 'ModelComparison':
        """
        Add a single model to the comparison.
        
        Args:
            name: Name identifier for the model
            model: Trained model object
            
        Returns:
            self: For method chaining
        """
        self.models[name] = model
        print(f"✓ Added model: {name}")
        return self
    
    def add_models(self, models: Dict[str, Any]) -> 'ModelComparison':
        """
        Add multiple models to the comparison.
        
        Args:
            models: Dictionary mapping names to model objects
            
        Returns:
            self: For method chaining
        """
        for name, model in models.items():
            self.models[name] = model
        
        print(f"✓ Added {len(models)} models: {list(models.keys())}")
        return self
    
    def compare(
        self,
        X_test: Union[pd.DataFrame, np.ndarray],
        y_test: Union[pd.Series, np.ndarray],
        X_train: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        y_train: Optional[Union[pd.Series, np.ndarray]] = None,
        cv_folds: int = 5
    ) -> pd.DataFrame:
        """
        Compare all models on the test data.
        
        Args:
            X_test: Test features
            y_test: Test target
            X_train: Training features (for CV comparison)
            y_train: Training target (for CV comparison)
            cv_folds: Number of CV folds if training data provided
            
        Returns:
            DataFrame with comparison results
        """
        if not self.models:
            raise ValueError("No models to compare. Use add_model() first.")
        
        print(f"\n{'='*60}")
        print(f"Comparing {len(self.models)} models for {self.task_type}")
        print(f"{'='*60}\n")
        
        comparison_data = []
        
        for name, model in self.models.items():
            print(f"Evaluating {name}...")
            
            # Make predictions
            y_pred = model.predict(X_test)
            
            # Get probabilities if available (for classification)
            y_proba = None
            if self.task_type == 'classification' and hasattr(model, 'predict_proba'):
                try:
                    y_proba = model.predict_proba(X_test)
                except:
                    pass
            
            # Calculate metrics
            if self.task_type == 'classification':
                metrics = self._calculate_classification_metrics(y_test, y_pred, y_proba)
            else:
                metrics = self._calculate_regression_metrics(y_test, y_pred)
            
            # Calculate CV score if training data provided
            if X_train is not None and y_train is not None:
                scoring = 'accuracy' if self.task_type == 'classification' else 'neg_root_mean_squared_error'
                cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring=scoring)
                
                if self.task_type == 'classification':
                    metrics['cv_score'] = cv_scores.mean()
                    metrics['cv_std'] = cv_scores.std()
                else:
                    metrics['cv_score'] = -cv_scores.mean()  # Convert back to positive RMSE
                    metrics['cv_std'] = cv_scores.std()
            
            # Store results
            self.results[name] = {
                'metrics': metrics,
                'y_pred': y_pred,
                'y_proba': y_proba
            }
            
            # Add to comparison data
            row = {'Model': name}
            row.update(metrics)
            comparison_data.append(row)
        
        # Create comparison DataFrame
        comparison_df = pd.DataFrame(comparison_data)
        
        # Sort and rank
        if self.task_type == 'classification':
            comparison_df = comparison_df.sort_values('accuracy', ascending=False)
        else:
            comparison_df = comparison_df.sort_values('rmse', ascending=True)
        
        comparison_df['Rank'] = range(1, len(comparison_df) + 1)
        comparison_df = comparison_df.reset_index(drop=True)
        
        # Reorder columns
        cols = ['Rank', 'Model'] + [c for c in comparison_df.columns if c not in ['Rank', 'Model']]
        comparison_df = comparison_df[cols]
        
        self.ranking = comparison_df
        
        print(f"\n✓ Comparison complete")
        
        return comparison_df
    
    def _calculate_classification_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        y_proba: Optional[np.ndarray] = None
    ) -> Dict[str, float]:
        """Calculate classification metrics."""
        from sklearn.metrics import (
            accuracy_score, precision_score, recall_score,
            f1_score, roc_auc_score
        )
        
        metrics = {
            'accuracy': accuracy_score(y_true, y_pred),
            'precision': precision_score(y_true, y_pred, average='weighted', zero_division=0),
            'recall': recall_score(y_true, y_pred, average='weighted', zero_division=0),
            'f1_score': f1_score(y_true, y_pred, average='weighted', zero_division=0),
        }
        
        # ROC-AUC if probabilities available
        if y_proba is not None:
            try:
                n_classes = len(np.unique(y_true))
                if n_classes == 2:
                    if y_proba.ndim > 1:
                        metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                    else:
                        metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
                else:
                    metrics['roc_auc'] = roc_auc_score(y_true, y_proba, multi_class='ovr', average='weighted')
            except:
                metrics['roc_auc'] = None
        
        return metrics
    
    def _calculate_regression_metrics(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate regression metrics."""
        from sklearn.metrics import (
            mean_squared_error, mean_absolute_error, r2_score
        )
        
        mse = mean_squared_error(y_true, y_pred)
        
        metrics = {
            'rmse': np.sqrt(mse),
            'mse': mse,
            'mae': mean_absolute_error(y_true, y_pred),
            'r2_score': r2_score(y_true, y_pred),
        }
        
        # MAPE
        try:
            mask = y_true != 0
            if mask.sum() > 0:
                metrics['mape'] = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
        except:
            pass
        
        return metrics
    
    def get_best_model(self) -> Tuple[str, Any]:
        """
        Get the best performing model.
        
        Returns:
            Tuple of (model_name, model_object)
        """
        if self.ranking is None:
            raise ValueError("Run compare() first")
        
        best_name = self.ranking.iloc[0]['Model']
        return best_name, self.models[best_name]
    
    def get_model_metrics(self, model_name: str) -> Dict[str, float]:
        """
        Get metrics for a specific model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary of metrics
        """
        if model_name not in self.results:
            raise ValueError(f"Model '{model_name}' not found in results")
        
        return self.results[model_name]['metrics'].copy()
    
    def plot_comparison(
        self,
        metrics: Optional[List[str]] = None,
        figsize: tuple = (12, 6),
        save_path: Optional[str] = None
    ):
        """
        Plot comparison of model metrics.
        
        Args:
            metrics: List of metrics to plot (None = default metrics)
            figsize: Figure size
            save_path: Path to save the plot
        """
        if self.ranking is None:
            raise ValueError("Run compare() first")
        
        # Default metrics based on task type
        if metrics is None:
            if self.task_type == 'classification':
                metrics = ['accuracy', 'precision', 'recall', 'f1_score']
            else:
                metrics = ['rmse', 'mae', 'r2_score']
        
        # Filter metrics that exist in the ranking
        metrics = [m for m in metrics if m in self.ranking.columns]
        
        # Prepare data for plotting
        plot_data = self.ranking[['Model'] + metrics].melt(
            id_vars=['Model'],
            value_vars=metrics,
            var_name='Metric',
            value_name='Value'
        )
        
        # Create plot
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.barplot(
            data=plot_data,
            x='Model',
            y='Value',
            hue='Metric',
            ax=ax
        )
        
        ax.set_title(f'Model Comparison - {self.task_type.capitalize()}', fontsize=14, fontweight='bold')
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.legend(title='Metric', bbox_to_anchor=(1.02, 1), loc='upper left')
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def plot_metric_comparison(
        self,
        metric: str,
        figsize: tuple = (10, 6),
        save_path: Optional[str] = None
    ):
        """
        Plot comparison for a single metric across all models.
        
        Args:
            metric: Metric name to plot
            figsize: Figure size
            save_path: Path to save the plot
        """
        if self.ranking is None:
            raise ValueError("Run compare() first")
        
        if metric not in self.ranking.columns:
            raise ValueError(f"Metric '{metric}' not found")
        
        fig, ax = plt.subplots(figsize=figsize)
        
        # Sort by metric value
        if metric in ['rmse', 'mse', 'mae', 'mape']:
            sorted_df = self.ranking.sort_values(metric, ascending=True)
            colors = plt.cm.RdYlGn(np.linspace(0.8, 0.2, len(sorted_df)))
        else:
            sorted_df = self.ranking.sort_values(metric, ascending=False)
            colors = plt.cm.RdYlGn(np.linspace(0.2, 0.8, len(sorted_df)))
        
        bars = ax.barh(sorted_df['Model'], sorted_df[metric], color=colors)
        
        # Add value labels
        for bar, val in zip(bars, sorted_df[metric]):
            ax.text(bar.get_width() + 0.01, bar.get_y() + bar.get_height()/2,
                   f'{val:.4f}', va='center', fontsize=10)
        
        ax.set_xlabel(metric, fontsize=12)
        ax.set_title(f'Model Comparison - {metric}', fontsize=14, fontweight='bold')
        ax.invert_yaxis()
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def plot_radar(
        self,
        metrics: Optional[List[str]] = None,
        figsize: tuple = (10, 10),
        save_path: Optional[str] = None
    ):
        """
        Create radar/spider chart comparing models across metrics.
        
        Args:
            metrics: List of metrics to include
            figsize: Figure size
            save_path: Path to save the plot
        """
        if self.ranking is None:
            raise ValueError("Run compare() first")
        
        # Default metrics
        if metrics is None:
            if self.task_type == 'classification':
                metrics = ['accuracy', 'precision', 'recall', 'f1_score']
            else:
                metrics = ['r2_score']  # Normalized metrics work better for radar
        
        metrics = [m for m in metrics if m in self.ranking.columns]
        
        if len(metrics) < 3:
            print("Need at least 3 metrics for radar plot")
            return
        
        # Normalize metrics to 0-1 range
        normalized = self.ranking[metrics].copy()
        for col in metrics:
            min_val = normalized[col].min()
            max_val = normalized[col].max()
            if max_val != min_val:
                if col in ['rmse', 'mse', 'mae', 'mape']:
                    # Invert for error metrics (lower is better)
                    normalized[col] = 1 - (normalized[col] - min_val) / (max_val - min_val)
                else:
                    normalized[col] = (normalized[col] - min_val) / (max_val - min_val)
        
        # Create radar chart
        angles = np.linspace(0, 2 * np.pi, len(metrics), endpoint=False).tolist()
        angles += angles[:1]  # Complete the circle
        
        fig, ax = plt.subplots(figsize=figsize, subplot_kw=dict(polar=True))
        
        colors = plt.cm.Set1(np.linspace(0, 1, len(self.ranking)))
        
        for idx, (_, row) in enumerate(self.ranking.iterrows()):
            values = normalized.iloc[idx].tolist()
            values += values[:1]
            
            ax.plot(angles, values, 'o-', linewidth=2, label=row['Model'], color=colors[idx])
            ax.fill(angles, values, alpha=0.1, color=colors[idx])
        
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(metrics, fontsize=10)
        ax.set_title('Model Comparison Radar Chart', fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def print_summary(self):
        """Print formatted comparison summary."""
        if self.ranking is None:
            print("No comparison results. Run compare() first.")
            return
        
        print(f"\n{'='*70}")
        print(f"MODEL COMPARISON SUMMARY - {self.task_type.upper()}")
        print(f"{'='*70}\n")
        
        # Get best model
        best_name, _ = self.get_best_model()
        
        print(f"🏆 Best Model: {best_name}")
        
        if self.task_type == 'classification':
            best_metrics = self.results[best_name]['metrics']
            print(f"   Accuracy: {best_metrics['accuracy']:.4f}")
            print(f"   F1 Score: {best_metrics['f1_score']:.4f}")
            if 'roc_auc' in best_metrics and best_metrics['roc_auc'] is not None:
                print(f"   ROC-AUC:  {best_metrics['roc_auc']:.4f}")
        else:
            best_metrics = self.results[best_name]['metrics']
            print(f"   RMSE:     {best_metrics['rmse']:.4f}")
            print(f"   MAE:      {best_metrics['mae']:.4f}")
            print(f"   R²:       {best_metrics['r2_score']:.4f}")
        
        print(f"\n{'='*70}")
        print("Full Rankings:")
        print(f"{'='*70}\n")
        
        print(self.ranking.to_string(index=False))
        
        print(f"\n{'='*70}\n")
    
    def __repr__(self) -> str:
        """String representation of the ModelComparison."""
        return f"ModelComparison(task_type='{self.task_type}', models={len(self.models)}, compared={self.ranking is not None})"
