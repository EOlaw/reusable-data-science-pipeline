"""
Model Explainer Module
======================

This module provides the ModelExplainer class for interpreting machine
learning models using SHAP (SHapley Additive exPlanations) values.

Classes:
    ModelExplainer: Main class for model explainability operations
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Any
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    SHAP_AVAILABLE = False
    print("Warning: SHAP not installed. Install with: pip install shap")


class ModelExplainer:
    """
    A class for explaining machine learning model predictions using SHAP.
    
    This class provides methods to calculate SHAP values and generate
    various explanation plots for model interpretation.
    
    Attributes:
        model: The trained model to explain
        explainer: SHAP explainer object
        shap_values: Calculated SHAP values
        feature_names (List[str]): Names of features
        
    Example:
        >>> explainer = ModelExplainer(model, X_train)
        >>> explainer.calculate_shap_values(X_test)
        >>> explainer.plot_summary()
    """
    
    def __init__(
        self,
        model: Any,
        X_background: Optional[Union[pd.DataFrame, np.ndarray]] = None,
        feature_names: Optional[List[str]] = None,
        model_type: str = 'auto'
    ):
        """
        Initialize the ModelExplainer.
        
        Args:
            model: Trained model to explain
            X_background: Background data for SHAP explainer
            feature_names: Names of features
            model_type: Type of explainer ('auto', 'tree', 'linear', 'kernel')
        """
        if not SHAP_AVAILABLE:
            raise ImportError("SHAP is required. Install with: pip install shap")
        
        self.model = model
        self.explainer = None
        self.shap_values = None
        self.expected_value = None
        self._X_explain = None
        
        # Set feature names
        if feature_names is not None:
            self.feature_names = list(feature_names)
        elif isinstance(X_background, pd.DataFrame):
            self.feature_names = X_background.columns.tolist()
        else:
            self.feature_names = None
        
        # Initialize explainer if background data provided
        if X_background is not None:
            self._init_explainer(X_background, model_type)
    
    def _init_explainer(
        self,
        X_background: Union[pd.DataFrame, np.ndarray],
        model_type: str = 'auto'
    ):
        """
        Initialize the SHAP explainer.
        
        Args:
            X_background: Background/training data
            model_type: Type of explainer to use
        """
        # Convert to numpy if DataFrame
        if isinstance(X_background, pd.DataFrame):
            if self.feature_names is None:
                self.feature_names = X_background.columns.tolist()
            X_background = X_background.values
        
        # Sample background data if too large
        if len(X_background) > 100:
            indices = np.random.choice(len(X_background), 100, replace=False)
            X_background = X_background[indices]
        
        # Auto-detect model type
        if model_type == 'auto':
            model_name = type(self.model).__name__.lower()
            
            if any(tree_name in model_name for tree_name in 
                   ['forest', 'tree', 'xgb', 'lgbm', 'lightgbm', 'gradient', 'catboost']):
                model_type = 'tree'
            elif any(linear_name in model_name for linear_name in 
                     ['linear', 'logistic', 'ridge', 'lasso', 'elastic']):
                model_type = 'linear'
            else:
                model_type = 'kernel'
        
        # Create appropriate explainer
        try:
            if model_type == 'tree':
                self.explainer = shap.TreeExplainer(self.model)
            elif model_type == 'linear':
                self.explainer = shap.LinearExplainer(self.model, X_background)
            else:
                # Use KernelExplainer as fallback
                if hasattr(self.model, 'predict_proba'):
                    self.explainer = shap.KernelExplainer(
                        self.model.predict_proba,
                        X_background
                    )
                else:
                    self.explainer = shap.KernelExplainer(
                        self.model.predict,
                        X_background
                    )
            
            self.expected_value = self.explainer.expected_value
            print(f"✓ Initialized {model_type} SHAP explainer")
            
        except Exception as e:
            print(f"Warning: Could not create {model_type} explainer: {e}")
            print("Falling back to KernelExplainer...")
            
            if hasattr(self.model, 'predict_proba'):
                self.explainer = shap.KernelExplainer(
                    self.model.predict_proba,
                    X_background
                )
            else:
                self.explainer = shap.KernelExplainer(
                    self.model.predict,
                    X_background
                )
            self.expected_value = self.explainer.expected_value
    
    def calculate_shap_values(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        check_additivity: bool = False
    ) -> np.ndarray:
        """
        Calculate SHAP values for given data.
        
        Args:
            X: Data to explain
            check_additivity: Whether to check SHAP additivity
            
        Returns:
            Array of SHAP values
        """
        if self.explainer is None:
            raise ValueError("Explainer not initialized. Provide X_background in __init__")
        
        # Store for later use
        if isinstance(X, pd.DataFrame):
            if self.feature_names is None:
                self.feature_names = X.columns.tolist()
            self._X_explain = X.copy()
            X_values = X.values
        else:
            self._X_explain = pd.DataFrame(X, columns=self.feature_names)
            X_values = X
        
        print("Calculating SHAP values...")
        
        try:
            self.shap_values = self.explainer.shap_values(
                X_values,
                check_additivity=check_additivity
            )
        except Exception as e:
            print(f"Warning: {e}")
            self.shap_values = self.explainer.shap_values(X_values)
        
        print(f"✓ Calculated SHAP values for {len(X_values)} samples")
        
        return self.shap_values
    
    def get_feature_importance(
        self,
        class_index: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Get global feature importance based on mean absolute SHAP values.
        
        Args:
            class_index: For multiclass, which class to analyze
            
        Returns:
            DataFrame with feature importances
        """
        if self.shap_values is None:
            raise ValueError("Run calculate_shap_values() first")
        
        # Handle multiclass/multi-output
        if isinstance(self.shap_values, list):
            if class_index is not None:
                values = self.shap_values[class_index]
            else:
                values = self.shap_values[1] if len(self.shap_values) > 1 else self.shap_values[0]
        else:
            values = self.shap_values
        
        # Calculate mean absolute SHAP values
        mean_shap = np.abs(values).mean(axis=0)
        
        # Create DataFrame
        if self.feature_names is None:
            feature_names = [f"Feature_{i}" for i in range(len(mean_shap))]
        else:
            feature_names = self.feature_names
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'mean_abs_shap': mean_shap
        }).sort_values('mean_abs_shap', ascending=False).reset_index(drop=True)
        
        return importance_df
    
    def plot_summary(
        self,
        plot_type: str = 'bar',
        max_display: int = 20,
        class_index: Optional[int] = None,
        save_path: Optional[str] = None,
        figsize: tuple = (10, 8)
    ):
        """
        Generate SHAP summary plot.
        
        Args:
            plot_type: Type of plot ('bar', 'beeswarm', 'violin')
            max_display: Maximum features to display
            class_index: For multiclass, which class to plot
            save_path: Path to save the plot
            figsize: Figure size
        """
        if self.shap_values is None:
            raise ValueError("Run calculate_shap_values() first")
        
        # Handle multiclass
        if isinstance(self.shap_values, list):
            if class_index is not None:
                shap_vals = self.shap_values[class_index]
            else:
                shap_vals = self.shap_values[1] if len(self.shap_values) > 1 else self.shap_values[0]
        else:
            shap_vals = self.shap_values
        
        plt.figure(figsize=figsize)
        
        if plot_type == 'bar':
            shap.summary_plot(
                shap_vals,
                self._X_explain,
                plot_type='bar',
                max_display=max_display,
                show=False
            )
        elif plot_type in ['beeswarm', 'dot']:
            shap.summary_plot(
                shap_vals,
                self._X_explain,
                max_display=max_display,
                show=False
            )
        elif plot_type == 'violin':
            shap.summary_plot(
                shap_vals,
                self._X_explain,
                plot_type='violin',
                max_display=max_display,
                show=False
            )
        
        plt.title("SHAP Feature Importance", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def plot_waterfall(
        self,
        sample_index: int = 0,
        class_index: Optional[int] = None,
        max_display: int = 15,
        save_path: Optional[str] = None
    ):
        """
        Generate SHAP waterfall plot for a single prediction.
        
        Args:
            sample_index: Index of the sample to explain
            class_index: For multiclass, which class to explain
            max_display: Maximum features to display
            save_path: Path to save the plot
        """
        if self.shap_values is None:
            raise ValueError("Run calculate_shap_values() first")
        
        # Handle multiclass
        if isinstance(self.shap_values, list):
            if class_index is not None:
                shap_vals = self.shap_values[class_index]
                exp_val = self.expected_value[class_index] if isinstance(self.expected_value, (list, np.ndarray)) else self.expected_value
            else:
                shap_vals = self.shap_values[1] if len(self.shap_values) > 1 else self.shap_values[0]
                exp_val = self.expected_value[1] if isinstance(self.expected_value, (list, np.ndarray)) and len(self.expected_value) > 1 else self.expected_value
        else:
            shap_vals = self.shap_values
            exp_val = self.expected_value
        
        # Create Explanation object for new SHAP API
        if hasattr(shap, 'Explanation'):
            explanation = shap.Explanation(
                values=shap_vals[sample_index],
                base_values=exp_val if np.isscalar(exp_val) else exp_val[0],
                data=self._X_explain.iloc[sample_index].values if hasattr(self._X_explain, 'iloc') else self._X_explain[sample_index],
                feature_names=self.feature_names
            )
            
            plt.figure(figsize=(10, 8))
            shap.waterfall_plot(explanation, max_display=max_display, show=False)
        else:
            # Fallback for older SHAP versions
            shap.force_plot(
                exp_val,
                shap_vals[sample_index],
                self._X_explain.iloc[sample_index] if hasattr(self._X_explain, 'iloc') else self._X_explain[sample_index],
                matplotlib=True,
                show=False
            )
        
        plt.title(f"SHAP Waterfall Plot - Sample {sample_index}", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def plot_dependence(
        self,
        feature: Union[str, int],
        interaction_feature: Optional[Union[str, int]] = 'auto',
        class_index: Optional[int] = None,
        save_path: Optional[str] = None,
        figsize: tuple = (10, 6)
    ):
        """
        Generate SHAP dependence plot for a feature.
        
        Args:
            feature: Feature name or index
            interaction_feature: Feature for interaction coloring
            class_index: For multiclass, which class to analyze
            save_path: Path to save the plot
            figsize: Figure size
        """
        if self.shap_values is None:
            raise ValueError("Run calculate_shap_values() first")
        
        # Handle multiclass
        if isinstance(self.shap_values, list):
            if class_index is not None:
                shap_vals = self.shap_values[class_index]
            else:
                shap_vals = self.shap_values[1] if len(self.shap_values) > 1 else self.shap_values[0]
        else:
            shap_vals = self.shap_values
        
        plt.figure(figsize=figsize)
        
        shap.dependence_plot(
            feature,
            shap_vals,
            self._X_explain,
            interaction_index=interaction_feature,
            show=False
        )
        
        plt.title(f"SHAP Dependence Plot - {feature}", fontsize=14, fontweight='bold')
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def plot_force(
        self,
        sample_index: int = 0,
        class_index: Optional[int] = None,
        save_path: Optional[str] = None
    ):
        """
        Generate SHAP force plot for a single prediction.
        
        Args:
            sample_index: Index of the sample to explain
            class_index: For multiclass, which class to explain
            save_path: Path to save the plot
        """
        if self.shap_values is None:
            raise ValueError("Run calculate_shap_values() first")
        
        # Handle multiclass
        if isinstance(self.shap_values, list):
            if class_index is not None:
                shap_vals = self.shap_values[class_index]
                exp_val = self.expected_value[class_index] if isinstance(self.expected_value, (list, np.ndarray)) else self.expected_value
            else:
                shap_vals = self.shap_values[1] if len(self.shap_values) > 1 else self.shap_values[0]
                exp_val = self.expected_value[1] if isinstance(self.expected_value, (list, np.ndarray)) and len(self.expected_value) > 1 else self.expected_value
        else:
            shap_vals = self.shap_values
            exp_val = self.expected_value
        
        plt.figure(figsize=(12, 3))
        
        shap.force_plot(
            exp_val,
            shap_vals[sample_index],
            self._X_explain.iloc[sample_index] if hasattr(self._X_explain, 'iloc') else self._X_explain[sample_index],
            matplotlib=True,
            show=False
        )
        
        if save_path:
            plt.savefig(save_path, dpi=150, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        
        plt.show()
    
    def explain_prediction(
        self,
        sample_index: int = 0,
        top_n: int = 10,
        class_index: Optional[int] = None
    ) -> pd.DataFrame:
        """
        Get detailed explanation for a single prediction.
        
        Args:
            sample_index: Index of the sample
            top_n: Number of top features to show
            class_index: For multiclass, which class to explain
            
        Returns:
            DataFrame with feature contributions
        """
        if self.shap_values is None:
            raise ValueError("Run calculate_shap_values() first")
        
        # Handle multiclass
        if isinstance(self.shap_values, list):
            if class_index is not None:
                shap_vals = self.shap_values[class_index][sample_index]
            else:
                idx = 1 if len(self.shap_values) > 1 else 0
                shap_vals = self.shap_values[idx][sample_index]
        else:
            shap_vals = self.shap_values[sample_index]
        
        # Get feature values
        if hasattr(self._X_explain, 'iloc'):
            feature_vals = self._X_explain.iloc[sample_index].values
        else:
            feature_vals = self._X_explain[sample_index]
        
        # Create explanation DataFrame
        explanation_df = pd.DataFrame({
            'feature': self.feature_names or [f"Feature_{i}" for i in range(len(shap_vals))],
            'value': feature_vals,
            'shap_value': shap_vals,
            'abs_shap': np.abs(shap_vals)
        }).sort_values('abs_shap', ascending=False).head(top_n)
        
        explanation_df['direction'] = np.where(
            explanation_df['shap_value'] > 0,
            '↑ Increases prediction',
            '↓ Decreases prediction'
        )
        
        return explanation_df[['feature', 'value', 'shap_value', 'direction']].reset_index(drop=True)
    
    def __repr__(self) -> str:
        """String representation of the ModelExplainer."""
        status = "ready" if self.explainer is not None else "not initialized"
        has_values = self.shap_values is not None
        return f"ModelExplainer(status='{status}', shap_values_calculated={has_values})"
