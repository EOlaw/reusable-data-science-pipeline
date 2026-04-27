"""
Data Science Template Package
=============================

A production-ready, reusable data science template for machine learning projects.

Modules:
    - data_loader: Load and inspect datasets
    - data_cleaner: Clean and preprocess data
    - feature_engineer: Transform and engineer features
    - model_trainer: Train classification and regression models
    - model_evaluator: Evaluate model performance
    - model_explainer: SHAP-based model explainability
    - model_comparison: Compare and rank multiple models
    - visualization: Generate EDA and evaluation plots
    - utils: Utility functions for saving/loading models

Example Usage:
    from src.data_loader import DataLoader
    from src.model_trainer import ModelTrainer
    
    loader = DataLoader()
    df = loader.load_csv('data/raw/dataset.csv')
"""

from .data_loader import DataLoader
from .data_cleaner import DataCleaner
from .feature_engineer import FeatureEngineer
from .model_trainer import ModelTrainer
from .model_evaluator import ModelEvaluator
from .model_explainer import ModelExplainer
from .model_comparison import ModelComparison
from .visualization import Visualizer
from .utils import ModelUtils

__version__ = "1.0.0"
__author__ = "Data Science Template"

__all__ = [
    "DataLoader",
    "DataCleaner",
    "FeatureEngineer",
    "ModelTrainer",
    "ModelEvaluator",
    "ModelExplainer",
    "ModelComparison",
    "Visualizer",
    "ModelUtils",
]
