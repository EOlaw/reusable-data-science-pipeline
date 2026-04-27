"""
Utilities Module
================

This module provides utility functions and classes for saving/loading
models, scalers, and making predictions on new data.

Classes:
    ModelUtils: Utility class for model persistence and prediction
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Any, Tuple
from pathlib import Path
import joblib
import json
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class ModelUtils:
    """
    Utility class for model persistence and prediction operations.
    
    This class provides methods to save and load trained models, scalers,
    encoders, and make predictions on new data.
    
    Attributes:
        models_dir (Path): Directory for saving models
        
    Example:
        >>> utils = ModelUtils(models_dir='models/')
        >>> utils.save_model(model, 'random_forest', scaler=scaler)
        >>> loaded_model, loaded_scaler = utils.load_model('random_forest')
    """
    
    def __init__(self, models_dir: str = 'models'):
        """
        Initialize ModelUtils.
        
        Args:
            models_dir: Directory path for saving/loading models
        """
        self.models_dir = Path(models_dir)
        self.models_dir.mkdir(parents=True, exist_ok=True)
    
    def save_model(
        self,
        model: Any,
        model_name: str,
        scaler: Optional[Any] = None,
        encoders: Optional[Dict] = None,
        feature_names: Optional[List[str]] = None,
        metadata: Optional[Dict] = None,
        overwrite: bool = True
    ) -> str:
        """
        Save a trained model along with associated artifacts.
        
        Args:
            model: Trained model object
            model_name: Name for the saved model
            scaler: Optional fitted scaler
            encoders: Optional dictionary of fitted encoders
            feature_names: Optional list of feature names
            metadata: Optional additional metadata
            overwrite: Whether to overwrite existing files
            
        Returns:
            Path to the saved model directory
        """
        # Create model-specific directory
        model_dir = self.models_dir / model_name
        model_dir.mkdir(parents=True, exist_ok=True)
        
        # Check for existing files
        model_path = model_dir / 'model.joblib'
        if model_path.exists() and not overwrite:
            raise FileExistsError(f"Model already exists at {model_path}. Use overwrite=True.")
        
        # Save model
        joblib.dump(model, model_path)
        print(f"✓ Model saved: {model_path}")
        
        # Save scaler if provided
        if scaler is not None:
            scaler_path = model_dir / 'scaler.joblib'
            joblib.dump(scaler, scaler_path)
            print(f"✓ Scaler saved: {scaler_path}")
        
        # Save encoders if provided
        if encoders is not None:
            encoders_path = model_dir / 'encoders.joblib'
            joblib.dump(encoders, encoders_path)
            print(f"✓ Encoders saved: {encoders_path}")
        
        # Create and save metadata
        model_metadata = {
            'model_name': model_name,
            'model_type': type(model).__name__,
            'saved_at': datetime.now().isoformat(),
            'has_scaler': scaler is not None,
            'has_encoders': encoders is not None,
            'feature_names': feature_names,
        }
        
        if metadata:
            model_metadata.update(metadata)
        
        metadata_path = model_dir / 'metadata.json'
        with open(metadata_path, 'w') as f:
            json.dump(model_metadata, f, indent=2, default=str)
        print(f"✓ Metadata saved: {metadata_path}")
        
        return str(model_dir)
    
    def load_model(
        self,
        model_name: str,
        load_scaler: bool = True,
        load_encoders: bool = True
    ) -> Tuple[Any, Optional[Any], Optional[Dict], Optional[Dict]]:
        """
        Load a saved model and its associated artifacts.
        
        Args:
            model_name: Name of the saved model
            load_scaler: Whether to load the scaler
            load_encoders: Whether to load encoders
            
        Returns:
            Tuple of (model, scaler, encoders, metadata)
        """
        model_dir = self.models_dir / model_name
        
        if not model_dir.exists():
            raise FileNotFoundError(f"Model directory not found: {model_dir}")
        
        # Load model
        model_path = model_dir / 'model.joblib'
        if not model_path.exists():
            raise FileNotFoundError(f"Model file not found: {model_path}")
        
        model = joblib.load(model_path)
        print(f"✓ Model loaded: {model_path}")
        
        # Load scaler if exists and requested
        scaler = None
        scaler_path = model_dir / 'scaler.joblib'
        if load_scaler and scaler_path.exists():
            scaler = joblib.load(scaler_path)
            print(f"✓ Scaler loaded: {scaler_path}")
        
        # Load encoders if exists and requested
        encoders = None
        encoders_path = model_dir / 'encoders.joblib'
        if load_encoders and encoders_path.exists():
            encoders = joblib.load(encoders_path)
            print(f"✓ Encoders loaded: {encoders_path}")
        
        # Load metadata
        metadata = None
        metadata_path = model_dir / 'metadata.json'
        if metadata_path.exists():
            with open(metadata_path, 'r') as f:
                metadata = json.load(f)
            print(f"✓ Metadata loaded: {metadata_path}")
        
        return model, scaler, encoders, metadata
    
    def predict_new_data(
        self,
        model_name: str,
        data: Union[pd.DataFrame, np.ndarray, Dict],
        return_proba: bool = False
    ) -> Union[np.ndarray, Tuple[np.ndarray, np.ndarray]]:
        """
        Make predictions on new data using a saved model.
        
        Args:
            model_name: Name of the saved model
            data: New data to predict (DataFrame, array, or dict for single record)
            return_proba: Whether to return probabilities (classification only)
            
        Returns:
            Predictions array, or tuple of (predictions, probabilities)
        """
        # Load model and artifacts
        model, scaler, encoders, metadata = self.load_model(model_name)
        
        # Convert dict to DataFrame for single predictions
        if isinstance(data, dict):
            data = pd.DataFrame([data])
        elif isinstance(data, np.ndarray):
            feature_names = metadata.get('feature_names') if metadata else None
            data = pd.DataFrame(data, columns=feature_names)
        
        # Get expected feature names
        feature_names = metadata.get('feature_names') if metadata else None
        
        # Ensure correct column order if feature names available
        if feature_names:
            # Check for missing columns
            missing_cols = set(feature_names) - set(data.columns)
            if missing_cols:
                print(f"Warning: Missing columns: {missing_cols}")
            
            # Reorder and select columns
            available_cols = [c for c in feature_names if c in data.columns]
            data = data[available_cols]
        
        # Apply scaler if available
        if scaler is not None:
            data_scaled = scaler.transform(data)
        else:
            data_scaled = data.values if isinstance(data, pd.DataFrame) else data
        
        # Make predictions
        predictions = model.predict(data_scaled)
        
        if return_proba and hasattr(model, 'predict_proba'):
            probabilities = model.predict_proba(data_scaled)
            return predictions, probabilities
        
        return predictions
    
    def list_saved_models(self) -> pd.DataFrame:
        """
        List all saved models with their metadata.
        
        Returns:
            DataFrame with model information
        """
        models_info = []
        
        for model_dir in self.models_dir.iterdir():
            if model_dir.is_dir():
                metadata_path = model_dir / 'metadata.json'
                
                info = {'name': model_dir.name}
                
                if metadata_path.exists():
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                    info.update({
                        'type': metadata.get('model_type', 'Unknown'),
                        'saved_at': metadata.get('saved_at', 'Unknown'),
                        'has_scaler': metadata.get('has_scaler', False),
                        'has_encoders': metadata.get('has_encoders', False),
                    })
                else:
                    info.update({
                        'type': 'Unknown',
                        'saved_at': 'Unknown',
                        'has_scaler': (model_dir / 'scaler.joblib').exists(),
                        'has_encoders': (model_dir / 'encoders.joblib').exists(),
                    })
                
                models_info.append(info)
        
        if not models_info:
            print("No saved models found.")
            return pd.DataFrame()
        
        return pd.DataFrame(models_info)
    
    def delete_model(self, model_name: str, confirm: bool = True) -> bool:
        """
        Delete a saved model and all associated files.
        
        Args:
            model_name: Name of the model to delete
            confirm: Whether to ask for confirmation
            
        Returns:
            True if deleted, False otherwise
        """
        model_dir = self.models_dir / model_name
        
        if not model_dir.exists():
            print(f"Model '{model_name}' not found.")
            return False
        
        if confirm:
            response = input(f"Delete model '{model_name}' and all files? (y/n): ")
            if response.lower() != 'y':
                print("Deletion cancelled.")
                return False
        
        import shutil
        shutil.rmtree(model_dir)
        print(f"✓ Model '{model_name}' deleted.")
        
        return True
    
    def export_model_report(
        self,
        model_name: str,
        output_path: Optional[str] = None
    ) -> str:
        """
        Export a detailed report about a saved model.
        
        Args:
            model_name: Name of the saved model
            output_path: Path for the report file
            
        Returns:
            Path to the generated report
        """
        model, scaler, encoders, metadata = self.load_model(model_name)
        
        if output_path is None:
            output_path = self.models_dir / model_name / 'model_report.txt'
        
        report_lines = [
            "=" * 60,
            f"MODEL REPORT: {model_name}",
            "=" * 60,
            "",
            "METADATA",
            "-" * 40,
        ]
        
        if metadata:
            for key, value in metadata.items():
                if key != 'feature_names':
                    report_lines.append(f"  {key}: {value}")
        
        report_lines.extend([
            "",
            "MODEL DETAILS",
            "-" * 40,
            f"  Type: {type(model).__name__}",
        ])
        
        # Add model-specific parameters
        if hasattr(model, 'get_params'):
            params = model.get_params()
            report_lines.append("  Parameters:")
            for param, value in list(params.items())[:10]:
                report_lines.append(f"    {param}: {value}")
        
        # Feature importance if available
        if hasattr(model, 'feature_importances_'):
            report_lines.extend([
                "",
                "FEATURE IMPORTANCE (Top 10)",
                "-" * 40,
            ])
            
            feature_names = metadata.get('feature_names') if metadata else None
            importances = model.feature_importances_
            
            if feature_names:
                importance_pairs = sorted(
                    zip(feature_names, importances),
                    key=lambda x: x[1],
                    reverse=True
                )[:10]
                
                for name, imp in importance_pairs:
                    report_lines.append(f"  {name}: {imp:.4f}")
        
        report_lines.extend([
            "",
            "ARTIFACTS",
            "-" * 40,
            f"  Scaler: {'Yes' if scaler else 'No'}",
            f"  Encoders: {'Yes' if encoders else 'No'}",
            "",
            "=" * 60,
        ])
        
        report_text = "\n".join(report_lines)
        
        with open(output_path, 'w') as f:
            f.write(report_text)
        
        print(f"✓ Report saved: {output_path}")
        
        return str(output_path)
    
    @staticmethod
    def create_sample_prediction_template(
        feature_names: List[str],
        output_path: str = 'prediction_template.csv'
    ) -> str:
        """
        Create a CSV template for making predictions.
        
        Args:
            feature_names: List of required feature names
            output_path: Path for the template file
            
        Returns:
            Path to the created template
        """
        template_df = pd.DataFrame(columns=feature_names)
        template_df.loc[0] = ['<enter_value>'] * len(feature_names)
        
        template_df.to_csv(output_path, index=False)
        print(f"✓ Prediction template created: {output_path}")
        
        return output_path


class ConfigManager:
    """
    Manager for loading and accessing configuration settings.
    
    This class provides methods to load YAML configuration files
    and access settings throughout the project.
    """
    
    def __init__(self, config_path: str = 'config/config.yaml'):
        """
        Initialize ConfigManager.
        
        Args:
            config_path: Path to the configuration file
        """
        self.config_path = Path(config_path)
        self.config: Dict = {}
        
        if self.config_path.exists():
            self.load_config()
    
    def load_config(self) -> Dict:
        """
        Load configuration from YAML file.
        
        Returns:
            Configuration dictionary
        """
        try:
            import yaml
            with open(self.config_path, 'r') as f:
                self.config = yaml.safe_load(f)
            print(f"✓ Configuration loaded from {self.config_path}")
        except ImportError:
            print("Warning: PyYAML not installed. Using default configuration.")
            self.config = self._get_default_config()
        except Exception as e:
            print(f"Warning: Could not load config: {e}. Using defaults.")
            self.config = self._get_default_config()
        
        return self.config
    
    def get(self, key: str, default: Any = None) -> Any:
        """
        Get a configuration value by key.
        
        Args:
            key: Configuration key (supports dot notation)
            default: Default value if key not found
            
        Returns:
            Configuration value
        """
        keys = key.split('.')
        value = self.config
        
        for k in keys:
            if isinstance(value, dict) and k in value:
                value = value[k]
            else:
                return default
        
        return value
    
    def _get_default_config(self) -> Dict:
        """Return default configuration."""
        return {
            'paths': {
                'raw_data': 'data/raw',
                'processed_data': 'data/processed',
                'models': 'models',
                'plots': 'outputs/plots',
                'reports': 'outputs/reports',
            },
            'data_processing': {
                'test_size': 0.2,
                'random_state': 42,
            },
            'model_training': {
                'cross_validation_folds': 5,
            },
        }
    
    def __repr__(self) -> str:
        """String representation."""
        return f"ConfigManager(config_path='{self.config_path}')"


def set_random_seed(seed: int = 42):
    """
    Set random seed for reproducibility across libraries.
    
    Args:
        seed: Random seed value
    """
    import random
    random.seed(seed)
    np.random.seed(seed)
    
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
    
    print(f"✓ Random seed set to {seed}")


def memory_usage(data: pd.DataFrame) -> pd.DataFrame:
    """
    Get detailed memory usage of a DataFrame.
    
    Args:
        data: DataFrame to analyze
        
    Returns:
        DataFrame with memory usage by column
    """
    memory_data = []
    
    for col in data.columns:
        col_memory = data[col].memory_usage(deep=True) / 1024**2  # MB
        memory_data.append({
            'column': col,
            'dtype': str(data[col].dtype),
            'memory_mb': round(col_memory, 4),
        })
    
    memory_df = pd.DataFrame(memory_data)
    memory_df = memory_df.sort_values('memory_mb', ascending=False).reset_index(drop=True)
    
    total_memory = data.memory_usage(deep=True).sum() / 1024**2
    print(f"Total memory usage: {total_memory:.2f} MB")
    
    return memory_df


def optimize_dtypes(data: pd.DataFrame, verbose: bool = True) -> pd.DataFrame:
    """
    Optimize DataFrame memory usage by converting dtypes.
    
    Args:
        data: DataFrame to optimize
        verbose: Whether to print optimization details
        
    Returns:
        Optimized DataFrame
    """
    initial_memory = data.memory_usage(deep=True).sum() / 1024**2
    
    optimized = data.copy()
    
    for col in optimized.columns:
        col_type = optimized[col].dtype
        
        if col_type == 'object':
            # Check if can be categorical
            num_unique = optimized[col].nunique()
            num_total = len(optimized[col])
            
            if num_unique / num_total < 0.5:
                optimized[col] = optimized[col].astype('category')
        
        elif np.issubdtype(col_type, np.integer):
            # Downcast integers
            optimized[col] = pd.to_numeric(optimized[col], downcast='integer')
        
        elif np.issubdtype(col_type, np.floating):
            # Downcast floats
            optimized[col] = pd.to_numeric(optimized[col], downcast='float')
    
    final_memory = optimized.memory_usage(deep=True).sum() / 1024**2
    
    if verbose:
        reduction = (1 - final_memory / initial_memory) * 100
        print(f"Memory: {initial_memory:.2f} MB → {final_memory:.2f} MB ({reduction:.1f}% reduction)")
    
    return optimized
