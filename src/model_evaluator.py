"""
Model Evaluator Module
======================

This module provides the ModelEvaluator class for comprehensive model
evaluation including metrics calculation, confusion matrix, and reports.

Classes:
    ModelEvaluator: Main class for model evaluation operations
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Any
from sklearn.metrics import (
    # Classification metrics
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    confusion_matrix,
    classification_report,
    roc_curve,
    precision_recall_curve,
    average_precision_score,
    log_loss,
    # Regression metrics
    mean_squared_error,
    mean_absolute_error,
    r2_score,
    mean_absolute_percentage_error,
    explained_variance_score
)
import warnings
warnings.filterwarnings('ignore')


class ModelEvaluator:
    """
    A class for evaluating machine learning models.
    
    This class provides comprehensive evaluation metrics for both
    classification and regression models.
    
    Attributes:
        task_type (str): 'classification' or 'regression'
        evaluation_results (Dict): Stored evaluation results
        
    Example:
        >>> evaluator = ModelEvaluator(task_type='classification')
        >>> metrics = evaluator.evaluate(y_true, y_pred, y_proba)
        >>> evaluator.print_report()
    """
    
    def __init__(self, task_type: str = 'classification'):
        """
        Initialize the ModelEvaluator.
        
        Args:
            task_type: Type of ML task ('classification' or 'regression')
        """
        if task_type not in ['classification', 'regression']:
            raise ValueError("task_type must be 'classification' or 'regression'")
        
        self.task_type = task_type
        self.evaluation_results: Dict[str, Dict] = {}
        self._current_model: Optional[str] = None
    
    def evaluate(
        self,
        y_true: Union[pd.Series, np.ndarray],
        y_pred: Union[pd.Series, np.ndarray],
        y_proba: Optional[np.ndarray] = None,
        model_name: str = 'model',
        average: str = 'weighted'
    ) -> Dict[str, float]:
        """
        Evaluate model predictions.
        
        Args:
            y_true: True labels/values
            y_pred: Predicted labels/values
            y_proba: Prediction probabilities (classification only)
            model_name: Name identifier for this evaluation
            average: Averaging method for multiclass ('weighted', 'macro', 'micro')
            
        Returns:
            Dictionary of evaluation metrics
        """
        self._current_model = model_name
        
        if self.task_type == 'classification':
            metrics = self._evaluate_classification(y_true, y_pred, y_proba, average)
        else:
            metrics = self._evaluate_regression(y_true, y_pred)
        
        self.evaluation_results[model_name] = {
            'metrics': metrics,
            'y_true': y_true,
            'y_pred': y_pred,
            'y_proba': y_proba
        }
        
        return metrics
    
    def _evaluate_classification(
        self,
        y_true: Union[pd.Series, np.ndarray],
        y_pred: Union[pd.Series, np.ndarray],
        y_proba: Optional[np.ndarray] = None,
        average: str = 'weighted'
    ) -> Dict[str, float]:
        """Calculate classification metrics."""
        metrics = {}
        
        # Convert to numpy arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Basic metrics
        metrics['accuracy'] = accuracy_score(y_true, y_pred)
        metrics['precision'] = precision_score(y_true, y_pred, average=average, zero_division=0)
        metrics['recall'] = recall_score(y_true, y_pred, average=average, zero_division=0)
        metrics['f1'] = f1_score(y_true, y_pred, average=average, zero_division=0)
        
        # ROC-AUC (requires probabilities)
        if y_proba is not None:
            try:
                n_classes = len(np.unique(y_true))
                if n_classes == 2:
                    # Binary classification
                    if y_proba.ndim > 1:
                        metrics['roc_auc'] = roc_auc_score(y_true, y_proba[:, 1])
                    else:
                        metrics['roc_auc'] = roc_auc_score(y_true, y_proba)
                    metrics['log_loss'] = log_loss(y_true, y_proba)
                else:
                    # Multiclass
                    metrics['roc_auc'] = roc_auc_score(
                        y_true, y_proba, multi_class='ovr', average=average
                    )
                    metrics['log_loss'] = log_loss(y_true, y_proba)
            except Exception as e:
                metrics['roc_auc'] = None
                metrics['log_loss'] = None
        
        # Confusion matrix
        metrics['confusion_matrix'] = confusion_matrix(y_true, y_pred)
        
        return metrics
    
    def _evaluate_regression(
        self,
        y_true: Union[pd.Series, np.ndarray],
        y_pred: Union[pd.Series, np.ndarray]
    ) -> Dict[str, float]:
        """Calculate regression metrics."""
        metrics = {}
        
        # Convert to numpy arrays
        y_true = np.array(y_true)
        y_pred = np.array(y_pred)
        
        # Basic metrics
        metrics['mse'] = mean_squared_error(y_true, y_pred)
        metrics['rmse'] = np.sqrt(metrics['mse'])
        metrics['mae'] = mean_absolute_error(y_true, y_pred)
        metrics['r2'] = r2_score(y_true, y_pred)
        metrics['explained_variance'] = explained_variance_score(y_true, y_pred)
        
        # MAPE (handle zeros)
        try:
            metrics['mape'] = mean_absolute_percentage_error(y_true, y_pred) * 100
        except:
            # Manual MAPE calculation with zero handling
            mask = y_true != 0
            if mask.sum() > 0:
                metrics['mape'] = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
            else:
                metrics['mape'] = None
        
        # Additional metrics
        metrics['max_error'] = np.max(np.abs(y_true - y_pred))
        metrics['median_ae'] = np.median(np.abs(y_true - y_pred))
        
        # Residuals statistics
        residuals = y_true - y_pred
        metrics['residuals_mean'] = np.mean(residuals)
        metrics['residuals_std'] = np.std(residuals)
        
        return metrics
    
    def get_confusion_matrix(
        self,
        model_name: Optional[str] = None,
        normalize: Optional[str] = None
    ) -> np.ndarray:
        """
        Get confusion matrix for a classification model.
        
        Args:
            model_name: Name of the model (None = most recent)
            normalize: Normalization method ('true', 'pred', 'all', None)
            
        Returns:
            Confusion matrix array
        """
        if self.task_type != 'classification':
            raise ValueError("Confusion matrix is only for classification")
        
        model_name = model_name or self._current_model
        if model_name not in self.evaluation_results:
            raise ValueError(f"No evaluation results for '{model_name}'")
        
        result = self.evaluation_results[model_name]
        y_true = result['y_true']
        y_pred = result['y_pred']
        
        cm = confusion_matrix(y_true, y_pred, normalize=normalize)
        
        return cm
    
    def get_classification_report(
        self,
        model_name: Optional[str] = None,
        output_dict: bool = False
    ) -> Union[str, Dict]:
        """
        Get detailed classification report.
        
        Args:
            model_name: Name of the model (None = most recent)
            output_dict: If True, return as dictionary
            
        Returns:
            Classification report string or dictionary
        """
        if self.task_type != 'classification':
            raise ValueError("Classification report is only for classification")
        
        model_name = model_name or self._current_model
        if model_name not in self.evaluation_results:
            raise ValueError(f"No evaluation results for '{model_name}'")
        
        result = self.evaluation_results[model_name]
        
        return classification_report(
            result['y_true'],
            result['y_pred'],
            output_dict=output_dict,
            zero_division=0
        )
    
    def get_roc_curve_data(
        self,
        model_name: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """
        Get ROC curve data for plotting.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary with 'fpr', 'tpr', 'thresholds'
        """
        if self.task_type != 'classification':
            raise ValueError("ROC curve is only for classification")
        
        model_name = model_name or self._current_model
        result = self.evaluation_results.get(model_name)
        
        if result is None or result['y_proba'] is None:
            raise ValueError("Probabilities required for ROC curve")
        
        y_true = result['y_true']
        y_proba = result['y_proba']
        
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]
        
        fpr, tpr, thresholds = roc_curve(y_true, y_proba)
        
        return {
            'fpr': fpr,
            'tpr': tpr,
            'thresholds': thresholds
        }
    
    def get_precision_recall_curve_data(
        self,
        model_name: Optional[str] = None
    ) -> Dict[str, np.ndarray]:
        """
        Get Precision-Recall curve data for plotting.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary with 'precision', 'recall', 'thresholds', 'average_precision'
        """
        if self.task_type != 'classification':
            raise ValueError("PR curve is only for classification")
        
        model_name = model_name or self._current_model
        result = self.evaluation_results.get(model_name)
        
        if result is None or result['y_proba'] is None:
            raise ValueError("Probabilities required for PR curve")
        
        y_true = result['y_true']
        y_proba = result['y_proba']
        
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]
        
        precision, recall, thresholds = precision_recall_curve(y_true, y_proba)
        avg_precision = average_precision_score(y_true, y_proba)
        
        return {
            'precision': precision,
            'recall': recall,
            'thresholds': thresholds,
            'average_precision': avg_precision
        }
    
    def get_residuals(
        self,
        model_name: Optional[str] = None
    ) -> np.ndarray:
        """
        Get residuals for a regression model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Array of residuals (y_true - y_pred)
        """
        if self.task_type != 'regression':
            raise ValueError("Residuals are only for regression")
        
        model_name = model_name or self._current_model
        result = self.evaluation_results.get(model_name)
        
        if result is None:
            raise ValueError(f"No evaluation results for '{model_name}'")
        
        return np.array(result['y_true']) - np.array(result['y_pred'])
    
    def print_report(self, model_name: Optional[str] = None):
        """
        Print a formatted evaluation report.
        
        Args:
            model_name: Name of the model (None = most recent)
        """
        model_name = model_name or self._current_model
        
        if model_name not in self.evaluation_results:
            print("No evaluation results available.")
            return
        
        metrics = self.evaluation_results[model_name]['metrics']
        
        print(f"\n{'='*50}")
        print(f"Evaluation Report: {model_name}")
        print(f"Task Type: {self.task_type}")
        print(f"{'='*50}\n")
        
        if self.task_type == 'classification':
            print("Classification Metrics:")
            print(f"  Accuracy:  {metrics['accuracy']:.4f}")
            print(f"  Precision: {metrics['precision']:.4f}")
            print(f"  Recall:    {metrics['recall']:.4f}")
            print(f"  F1 Score:  {metrics['f1']:.4f}")
            if metrics.get('roc_auc') is not None:
                print(f"  ROC-AUC:   {metrics['roc_auc']:.4f}")
            if metrics.get('log_loss') is not None:
                print(f"  Log Loss:  {metrics['log_loss']:.4f}")
            
            print("\nConfusion Matrix:")
            print(metrics['confusion_matrix'])
            
        else:
            print("Regression Metrics:")
            print(f"  RMSE:      {metrics['rmse']:.4f}")
            print(f"  MAE:       {metrics['mae']:.4f}")
            print(f"  R² Score:  {metrics['r2']:.4f}")
            if metrics.get('mape') is not None:
                print(f"  MAPE:      {metrics['mape']:.2f}%")
            print(f"  Max Error: {metrics['max_error']:.4f}")
            print(f"\nResiduals:")
            print(f"  Mean: {metrics['residuals_mean']:.4f}")
            print(f"  Std:  {metrics['residuals_std']:.4f}")
        
        print(f"\n{'='*50}\n")
    
    def compare_models(self) -> pd.DataFrame:
        """
        Compare all evaluated models.
        
        Returns:
            DataFrame with comparison of all models
        """
        if not self.evaluation_results:
            print("No models evaluated yet.")
            return pd.DataFrame()
        
        comparison_data = []
        
        for model_name, result in self.evaluation_results.items():
            metrics = result['metrics']
            
            if self.task_type == 'classification':
                row = {
                    'Model': model_name,
                    'Accuracy': metrics['accuracy'],
                    'Precision': metrics['precision'],
                    'Recall': metrics['recall'],
                    'F1 Score': metrics['f1'],
                    'ROC-AUC': metrics.get('roc_auc'),
                }
            else:
                row = {
                    'Model': model_name,
                    'RMSE': metrics['rmse'],
                    'MAE': metrics['mae'],
                    'R² Score': metrics['r2'],
                    'MAPE (%)': metrics.get('mape'),
                }
            
            comparison_data.append(row)
        
        comparison_df = pd.DataFrame(comparison_data)
        
        # Sort by primary metric
        if self.task_type == 'classification':
            comparison_df = comparison_df.sort_values('Accuracy', ascending=False)
        else:
            comparison_df = comparison_df.sort_values('RMSE', ascending=True)
        
        return comparison_df.reset_index(drop=True)
    
    def get_metrics(self, model_name: Optional[str] = None) -> Dict[str, float]:
        """
        Get metrics dictionary for a model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            Dictionary of metrics
        """
        model_name = model_name or self._current_model
        
        if model_name not in self.evaluation_results:
            raise ValueError(f"No evaluation results for '{model_name}'")
        
        return self.evaluation_results[model_name]['metrics'].copy()
    
    def __repr__(self) -> str:
        """String representation of the ModelEvaluator."""
        return f"ModelEvaluator(task_type='{self.task_type}', evaluated_models={len(self.evaluation_results)})"
