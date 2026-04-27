"""
Model Trainer Module
====================

This module provides the ModelTrainer class for training classification
and regression models with support for multiple algorithms and cross-validation.

Classes:
    ModelTrainer: Main class for model training operations
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Any, Tuple
from sklearn.linear_model import (
    LogisticRegression,
    LinearRegression,
    Ridge,
    Lasso,
    ElasticNet
)
from sklearn.ensemble import (
    RandomForestClassifier,
    RandomForestRegressor,
    GradientBoostingClassifier,
    GradientBoostingRegressor,
    AdaBoostClassifier,
    AdaBoostRegressor
)
from sklearn.svm import SVC, SVR
from sklearn.neighbors import KNeighborsClassifier, KNeighborsRegressor
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.naive_bayes import GaussianNB
from sklearn.model_selection import cross_val_score, GridSearchCV
import warnings
warnings.filterwarnings('ignore')

# Try to import XGBoost and LightGBM
try:
    from xgboost import XGBClassifier, XGBRegressor
    XGBOOST_AVAILABLE = True
except ImportError:
    XGBOOST_AVAILABLE = False

try:
    from lightgbm import LGBMClassifier, LGBMRegressor
    LIGHTGBM_AVAILABLE = True
except ImportError:
    LIGHTGBM_AVAILABLE = False


class ModelTrainer:
    """
    A class for training machine learning models.
    
    This class provides methods to train various classification and regression
    models with support for cross-validation and hyperparameter tuning.
    
    Attributes:
        task_type (str): 'classification' or 'regression'
        models (Dict): Dictionary of trained models
        best_model: The best performing model
        training_log (List[Dict]): Log of training operations
        
    Example:
        >>> trainer = ModelTrainer(task_type='classification')
        >>> trainer.train_model('random_forest', X_train, y_train)
        >>> predictions = trainer.predict(X_test)
    """
    
    # Available classification models
    CLASSIFICATION_MODELS = {
        'logistic_regression': LogisticRegression,
        'random_forest': RandomForestClassifier,
        'gradient_boosting': GradientBoostingClassifier,
        'decision_tree': DecisionTreeClassifier,
        'knn': KNeighborsClassifier,
        'svm': SVC,
        'naive_bayes': GaussianNB,
        'adaboost': AdaBoostClassifier,
    }
    
    # Available regression models
    REGRESSION_MODELS = {
        'linear_regression': LinearRegression,
        'ridge': Ridge,
        'lasso': Lasso,
        'elastic_net': ElasticNet,
        'random_forest': RandomForestRegressor,
        'gradient_boosting': GradientBoostingRegressor,
        'decision_tree': DecisionTreeRegressor,
        'knn': KNeighborsRegressor,
        'svr': SVR,
        'adaboost': AdaBoostRegressor,
    }
    
    # Default hyperparameters
    DEFAULT_PARAMS = {
        'logistic_regression': {'max_iter': 1000, 'random_state': 42},
        'random_forest': {'n_estimators': 100, 'random_state': 42, 'n_jobs': -1},
        'gradient_boosting': {'n_estimators': 100, 'random_state': 42},
        'decision_tree': {'random_state': 42},
        'knn': {'n_neighbors': 5},
        'svm': {'probability': True, 'random_state': 42},
        'svr': {},
        'naive_bayes': {},
        'adaboost': {'n_estimators': 50, 'random_state': 42},
        'linear_regression': {},
        'ridge': {'alpha': 1.0, 'random_state': 42},
        'lasso': {'alpha': 1.0, 'random_state': 42},
        'elastic_net': {'alpha': 1.0, 'l1_ratio': 0.5, 'random_state': 42},
        'xgboost': {'n_estimators': 100, 'random_state': 42, 'use_label_encoder': False, 'eval_metric': 'logloss'},
        'lightgbm': {'n_estimators': 100, 'random_state': 42, 'verbose': -1},
    }
    
    def __init__(self, task_type: str = 'classification'):
        """
        Initialize the ModelTrainer.
        
        Args:
            task_type: Type of ML task ('classification' or 'regression')
        """
        if task_type not in ['classification', 'regression']:
            raise ValueError("task_type must be 'classification' or 'regression'")
        
        self.task_type = task_type
        self.models: Dict[str, Any] = {}
        self.best_model = None
        self.best_model_name: Optional[str] = None
        self.training_log: List[Dict] = []
        self.feature_names: Optional[List[str]] = None
        
        # Add XGBoost and LightGBM if available
        if XGBOOST_AVAILABLE:
            self.CLASSIFICATION_MODELS['xgboost'] = XGBClassifier
            self.REGRESSION_MODELS['xgboost'] = XGBRegressor
        
        if LIGHTGBM_AVAILABLE:
            self.CLASSIFICATION_MODELS['lightgbm'] = LGBMClassifier
            self.REGRESSION_MODELS['lightgbm'] = LGBMRegressor
    
    def get_available_models(self) -> List[str]:
        """
        Get list of available models for the current task type.
        
        Returns:
            List of model names
        """
        if self.task_type == 'classification':
            return list(self.CLASSIFICATION_MODELS.keys())
        return list(self.REGRESSION_MODELS.keys())
    
    def train_model(
        self,
        model_name: str,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        params: Optional[Dict] = None,
        cv_folds: int = 5
    ) -> Any:
        """
        Train a single model.
        
        Args:
            model_name: Name of the model to train
            X_train: Training features
            y_train: Training target
            params: Custom hyperparameters (None = use defaults)
            cv_folds: Number of cross-validation folds
            
        Returns:
            Trained model
        """
        # Store feature names
        if isinstance(X_train, pd.DataFrame):
            self.feature_names = X_train.columns.tolist()
        
        # Get model class
        if self.task_type == 'classification':
            model_dict = self.CLASSIFICATION_MODELS
        else:
            model_dict = self.REGRESSION_MODELS
        
        if model_name not in model_dict:
            raise ValueError(f"Model '{model_name}' not available. Use get_available_models()")
        
        # Get parameters
        model_params = self.DEFAULT_PARAMS.get(model_name, {}).copy()
        if params:
            model_params.update(params)
        
        # Handle XGBoost specific parameters for regression
        if model_name == 'xgboost' and self.task_type == 'regression':
            model_params.pop('use_label_encoder', None)
            model_params['eval_metric'] = 'rmse'
        
        # Create and train model
        model_class = model_dict[model_name]
        model = model_class(**model_params)
        
        print(f"Training {model_name}...")
        model.fit(X_train, y_train)
        
        # Cross-validation score
        scoring = 'accuracy' if self.task_type == 'classification' else 'neg_root_mean_squared_error'
        cv_scores = cross_val_score(model, X_train, y_train, cv=cv_folds, scoring=scoring)
        
        if self.task_type == 'classification':
            cv_mean = cv_scores.mean()
            cv_std = cv_scores.std()
        else:
            cv_mean = -cv_scores.mean()  # Convert back to positive RMSE
            cv_std = cv_scores.std()
        
        # Store model
        self.models[model_name] = model
        
        # Log training
        self._log_training(model_name, cv_mean, cv_std, model_params)
        
        print(f"✓ {model_name} trained - CV Score: {cv_mean:.4f} (±{cv_std:.4f})")
        
        return model
    
    def train_multiple_models(
        self,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        models: Optional[List[str]] = None,
        cv_folds: int = 5
    ) -> Dict[str, Any]:
        """
        Train multiple models.
        
        Args:
            X_train: Training features
            y_train: Training target
            models: List of model names to train (None = all available)
            cv_folds: Number of cross-validation folds
            
        Returns:
            Dictionary of trained models
        """
        if models is None:
            models = self.get_available_models()
        
        print(f"\n{'='*50}")
        print(f"Training {len(models)} models for {self.task_type}")
        print(f"{'='*50}\n")
        
        for model_name in models:
            try:
                self.train_model(model_name, X_train, y_train, cv_folds=cv_folds)
            except Exception as e:
                print(f"✗ Error training {model_name}: {str(e)}")
        
        print(f"\n✓ Successfully trained {len(self.models)} models")
        
        return self.models
    
    def tune_hyperparameters(
        self,
        model_name: str,
        X_train: Union[pd.DataFrame, np.ndarray],
        y_train: Union[pd.Series, np.ndarray],
        param_grid: Dict[str, List],
        cv_folds: int = 5,
        n_jobs: int = -1
    ) -> Tuple[Any, Dict]:
        """
        Tune hyperparameters using GridSearchCV.
        
        Args:
            model_name: Name of the model to tune
            X_train: Training features
            y_train: Training target
            param_grid: Dictionary of parameters to search
            cv_folds: Number of cross-validation folds
            n_jobs: Number of parallel jobs
            
        Returns:
            Tuple of (best model, best parameters)
        """
        # Get base model
        if self.task_type == 'classification':
            model_class = self.CLASSIFICATION_MODELS[model_name]
        else:
            model_class = self.REGRESSION_MODELS[model_name]
        
        base_params = self.DEFAULT_PARAMS.get(model_name, {}).copy()
        base_model = model_class(**base_params)
        
        # Set up GridSearchCV
        scoring = 'accuracy' if self.task_type == 'classification' else 'neg_root_mean_squared_error'
        
        grid_search = GridSearchCV(
            base_model,
            param_grid,
            cv=cv_folds,
            scoring=scoring,
            n_jobs=n_jobs,
            verbose=1
        )
        
        print(f"Tuning hyperparameters for {model_name}...")
        grid_search.fit(X_train, y_train)
        
        # Store the best model
        self.models[f"{model_name}_tuned"] = grid_search.best_estimator_
        
        print(f"✓ Best parameters: {grid_search.best_params_}")
        print(f"✓ Best CV score: {grid_search.best_score_:.4f}")
        
        return grid_search.best_estimator_, grid_search.best_params_
    
    def predict(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        model_name: Optional[str] = None
    ) -> np.ndarray:
        """
        Make predictions using a trained model.
        
        Args:
            X: Features to predict
            model_name: Name of model to use (None = best model or first available)
            
        Returns:
            Array of predictions
        """
        model = self._get_model(model_name)
        return model.predict(X)
    
    def predict_proba(
        self,
        X: Union[pd.DataFrame, np.ndarray],
        model_name: Optional[str] = None
    ) -> np.ndarray:
        """
        Get prediction probabilities (classification only).
        
        Args:
            X: Features to predict
            model_name: Name of model to use
            
        Returns:
            Array of prediction probabilities
        """
        if self.task_type != 'classification':
            raise ValueError("predict_proba is only available for classification")
        
        model = self._get_model(model_name)
        
        if hasattr(model, 'predict_proba'):
            return model.predict_proba(X)
        else:
            raise ValueError(f"Model does not support predict_proba")
    
    def get_feature_importance(
        self,
        model_name: Optional[str] = None
    ) -> Optional[pd.DataFrame]:
        """
        Get feature importance from a trained model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            DataFrame with feature importances or None if not available
        """
        model = self._get_model(model_name)
        
        if hasattr(model, 'feature_importances_'):
            importances = model.feature_importances_
        elif hasattr(model, 'coef_'):
            importances = np.abs(model.coef_).flatten()
        else:
            print("Model does not have feature importances")
            return None
        
        if self.feature_names is None:
            feature_names = [f"feature_{i}" for i in range(len(importances))]
        else:
            feature_names = self.feature_names
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': importances
        }).sort_values('importance', ascending=False).reset_index(drop=True)
        
        return importance_df
    
    def set_best_model(self, model_name: str):
        """
        Set the best model manually.
        
        Args:
            model_name: Name of the model to set as best
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found in trained models")
        
        self.best_model = self.models[model_name]
        self.best_model_name = model_name
        print(f"✓ Best model set to: {model_name}")
    
    def get_model(self, model_name: str) -> Any:
        """
        Get a specific trained model.
        
        Args:
            model_name: Name of the model
            
        Returns:
            The trained model
        """
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found")
        return self.models[model_name]
    
    def get_training_summary(self) -> pd.DataFrame:
        """
        Get summary of all training operations.
        
        Returns:
            DataFrame with training summary
        """
        if not self.training_log:
            print("No models trained yet.")
            return pd.DataFrame()
        
        return pd.DataFrame(self.training_log)
    
    def _get_model(self, model_name: Optional[str] = None) -> Any:
        """Get a model by name or return best/first available."""
        if not self.models:
            raise ValueError("No models trained yet. Use train_model() first.")
        
        if model_name:
            if model_name not in self.models:
                raise ValueError(f"Model '{model_name}' not found")
            return self.models[model_name]
        
        if self.best_model is not None:
            return self.best_model
        
        # Return first model
        return list(self.models.values())[0]
    
    def _log_training(
        self,
        model_name: str,
        cv_score: float,
        cv_std: float,
        params: Dict
    ):
        """Log a training operation."""
        self.training_log.append({
            'model': model_name,
            'task_type': self.task_type,
            'cv_score': round(cv_score, 4),
            'cv_std': round(cv_std, 4),
            'params': str(params)[:100],
            'timestamp': pd.Timestamp.now()
        })
    
    def __repr__(self) -> str:
        """String representation of the ModelTrainer."""
        return f"ModelTrainer(task_type='{self.task_type}', trained_models={len(self.models)})"
