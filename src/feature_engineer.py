"""
Feature Engineer Module
=======================

This module provides the FeatureEngineer class for creating and transforming
features, including numeric transformations, categorical encoding, and
custom feature creation.

Classes:
    FeatureEngineer: Main class for feature engineering operations
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Callable, Tuple
from sklearn.preprocessing import (
    StandardScaler,
    MinMaxScaler,
    RobustScaler,
    LabelEncoder,
    OneHotEncoder
)
from sklearn.model_selection import train_test_split
import warnings
warnings.filterwarnings('ignore')


class FeatureEngineer:
    """
    A class for feature engineering and transformation.
    
    This class provides methods for numeric transformations, categorical
    encoding, feature scaling, custom feature creation, and train-test splitting.
    
    Attributes:
        data (pd.DataFrame): The dataset being transformed
        scaler: The fitted scaler object
        encoders (Dict): Fitted encoders for categorical columns
        feature_log (List[Dict]): Log of all feature operations
        
    Example:
        >>> fe = FeatureEngineer(df)
        >>> fe.add_log_transform(['price', 'quantity'])
        >>> fe.encode_categorical(['category', 'region'])
        >>> X_train, X_test, y_train, y_test = fe.prepare_for_modeling('target')
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the FeatureEngineer with a dataset.
        
        Args:
            data: The pandas DataFrame to transform
        """
        self.data = data.copy()
        self._original_data = data.copy()
        self.scaler = None
        self.encoders: Dict = {}
        self.feature_log: List[Dict] = []
        self._scaled_columns: List[str] = []
        self._encoded_columns: List[str] = []
    
    def add_log_transform(
        self,
        columns: List[str],
        handle_zeros: bool = True,
        suffix: str = '_log'
    ) -> 'FeatureEngineer':
        """
        Apply log transformation to specified columns.
        
        Args:
            columns: Columns to transform
            handle_zeros: If True, add 1 before log to handle zeros
            suffix: Suffix for new column names
            
        Returns:
            self: For method chaining
        """
        for col in columns:
            if col not in self.data.columns:
                continue
            
            new_col = f"{col}{suffix}"
            
            if handle_zeros:
                self.data[new_col] = np.log1p(self.data[col].clip(lower=0))
            else:
                self.data[new_col] = np.log(self.data[col])
        
        self._log_operation("log_transform", f"Applied to: {columns}")
        
        return self
    
    def add_sqrt_transform(
        self,
        columns: List[str],
        suffix: str = '_sqrt'
    ) -> 'FeatureEngineer':
        """
        Apply square root transformation to specified columns.
        
        Args:
            columns: Columns to transform
            suffix: Suffix for new column names
            
        Returns:
            self: For method chaining
        """
        for col in columns:
            if col not in self.data.columns:
                continue
            
            new_col = f"{col}{suffix}"
            self.data[new_col] = np.sqrt(self.data[col].clip(lower=0))
        
        self._log_operation("sqrt_transform", f"Applied to: {columns}")
        
        return self
    
    def add_power_transform(
        self,
        columns: List[str],
        power: float = 2,
        suffix: str = '_pow'
    ) -> 'FeatureEngineer':
        """
        Apply power transformation to specified columns.
        
        Args:
            columns: Columns to transform
            power: The power to raise values to
            suffix: Suffix for new column names
            
        Returns:
            self: For method chaining
        """
        for col in columns:
            if col not in self.data.columns:
                continue
            
            new_col = f"{col}{suffix}{int(power)}"
            self.data[new_col] = np.power(self.data[col], power)
        
        self._log_operation("power_transform", f"Applied power {power} to: {columns}")
        
        return self
    
    def add_binned_feature(
        self,
        column: str,
        bins: Union[int, List[float]],
        labels: Optional[List[str]] = None,
        suffix: str = '_binned'
    ) -> 'FeatureEngineer':
        """
        Create binned (discretized) version of a numeric column.
        
        Args:
            column: Column to bin
            bins: Number of bins or list of bin edges
            labels: Labels for the bins
            suffix: Suffix for new column name
            
        Returns:
            self: For method chaining
        """
        if column not in self.data.columns:
            print(f"Warning: Column {column} not found")
            return self
        
        new_col = f"{column}{suffix}"
        self.data[new_col] = pd.cut(
            self.data[column],
            bins=bins,
            labels=labels,
            include_lowest=True
        )
        
        self._log_operation("binning", f"Binned {column} into {bins} bins")
        
        return self
    
    def add_interaction_features(
        self,
        column_pairs: List[Tuple[str, str]],
        operations: List[str] = ['multiply']
    ) -> 'FeatureEngineer':
        """
        Create interaction features between column pairs.
        
        Args:
            column_pairs: List of (col1, col2) tuples
            operations: List of operations ('multiply', 'add', 'subtract', 'divide')
            
        Returns:
            self: For method chaining
        """
        for col1, col2 in column_pairs:
            if col1 not in self.data.columns or col2 not in self.data.columns:
                continue
            
            for op in operations:
                if op == 'multiply':
                    self.data[f"{col1}_x_{col2}"] = self.data[col1] * self.data[col2]
                elif op == 'add':
                    self.data[f"{col1}_plus_{col2}"] = self.data[col1] + self.data[col2]
                elif op == 'subtract':
                    self.data[f"{col1}_minus_{col2}"] = self.data[col1] - self.data[col2]
                elif op == 'divide':
                    self.data[f"{col1}_div_{col2}"] = self.data[col1] / self.data[col2].replace(0, np.nan)
        
        self._log_operation("interaction_features", f"Created from: {column_pairs}")
        
        return self
    
    def add_bmi_category(
        self,
        bmi_column: str,
        new_column: str = 'bmi_category'
    ) -> 'FeatureEngineer':
        """
        Create BMI category feature from BMI values.
        
        Args:
            bmi_column: Name of the BMI column
            new_column: Name for the new category column
            
        Returns:
            self: For method chaining
        """
        if bmi_column not in self.data.columns:
            print(f"Warning: Column {bmi_column} not found")
            return self
        
        conditions = [
            self.data[bmi_column] < 18.5,
            (self.data[bmi_column] >= 18.5) & (self.data[bmi_column] < 25),
            (self.data[bmi_column] >= 25) & (self.data[bmi_column] < 30),
            self.data[bmi_column] >= 30
        ]
        choices = ['Underweight', 'Normal', 'Overweight', 'Obese']
        
        self.data[new_column] = np.select(conditions, choices, default='Unknown')
        
        self._log_operation("bmi_category", f"Created from {bmi_column}")
        
        return self
    
    def add_age_group(
        self,
        age_column: str,
        new_column: str = 'age_group',
        bins: List[int] = [0, 18, 35, 50, 65, 100],
        labels: List[str] = ['Child', 'Young Adult', 'Adult', 'Middle Age', 'Senior']
    ) -> 'FeatureEngineer':
        """
        Create age group feature from age values.
        
        Args:
            age_column: Name of the age column
            new_column: Name for the new age group column
            bins: Age boundaries
            labels: Labels for each age group
            
        Returns:
            self: For method chaining
        """
        if age_column not in self.data.columns:
            print(f"Warning: Column {age_column} not found")
            return self
        
        self.data[new_column] = pd.cut(
            self.data[age_column],
            bins=bins,
            labels=labels,
            include_lowest=True
        )
        
        self._log_operation("age_group", f"Created from {age_column}")
        
        return self
    
    def add_custom_feature(
        self,
        name: str,
        func: Callable[[pd.DataFrame], pd.Series]
    ) -> 'FeatureEngineer':
        """
        Add a custom feature using a user-defined function.
        
        Args:
            name: Name for the new feature
            func: Function that takes DataFrame and returns Series
            
        Returns:
            self: For method chaining
            
        Example:
            >>> fe.add_custom_feature('revenue', lambda df: df['price'] * df['quantity'])
        """
        self.data[name] = func(self.data)
        self._log_operation("custom_feature", f"Created: {name}")
        
        return self
    
    def encode_categorical(
        self,
        columns: Optional[List[str]] = None,
        method: str = 'onehot',
        drop_original: bool = True,
        handle_unknown: str = 'ignore'
    ) -> 'FeatureEngineer':
        """
        Encode categorical columns.
        
        Args:
            columns: Columns to encode (None = all categorical)
            method: Encoding method ('onehot', 'label', 'frequency')
            drop_original: Whether to drop original columns after encoding
            handle_unknown: How to handle unknown categories ('error', 'ignore')
            
        Returns:
            self: For method chaining
        """
        if columns is None:
            columns = self.data.select_dtypes(include=['object', 'category']).columns.tolist()
        
        columns = [c for c in columns if c in self.data.columns]
        
        for col in columns:
            if method == 'onehot':
                # One-hot encoding
                dummies = pd.get_dummies(
                    self.data[col],
                    prefix=col,
                    dummy_na=False
                )
                self.data = pd.concat([self.data, dummies], axis=1)
                self._encoded_columns.extend(dummies.columns.tolist())
                
                if drop_original:
                    self.data = self.data.drop(columns=[col])
                
            elif method == 'label':
                # Label encoding
                le = LabelEncoder()
                self.data[f"{col}_encoded"] = le.fit_transform(
                    self.data[col].astype(str).fillna('missing')
                )
                self.encoders[col] = le
                self._encoded_columns.append(f"{col}_encoded")
                
                if drop_original:
                    self.data = self.data.drop(columns=[col])
                
            elif method == 'frequency':
                # Frequency encoding
                freq_map = self.data[col].value_counts(normalize=True).to_dict()
                self.data[f"{col}_freq"] = self.data[col].map(freq_map)
                self.encoders[col] = freq_map
                self._encoded_columns.append(f"{col}_freq")
                
                if drop_original:
                    self.data = self.data.drop(columns=[col])
        
        self._log_operation("encode_categorical", f"Method: {method}, Columns: {columns}")
        
        return self
    
    def scale_features(
        self,
        columns: Optional[List[str]] = None,
        method: str = 'standard',
        fit: bool = True
    ) -> 'FeatureEngineer':
        """
        Scale numeric features.
        
        Args:
            columns: Columns to scale (None = all numeric)
            method: Scaling method ('standard', 'minmax', 'robust')
            fit: Whether to fit the scaler (False for transform only)
            
        Returns:
            self: For method chaining
        """
        if columns is None:
            columns = self.data.select_dtypes(include=[np.number]).columns.tolist()
        
        columns = [c for c in columns if c in self.data.columns]
        
        if fit:
            if method == 'standard':
                self.scaler = StandardScaler()
            elif method == 'minmax':
                self.scaler = MinMaxScaler()
            elif method == 'robust':
                self.scaler = RobustScaler()
            
            self.data[columns] = self.scaler.fit_transform(self.data[columns])
        else:
            if self.scaler is None:
                raise ValueError("No fitted scaler available. Use fit=True first.")
            self.data[columns] = self.scaler.transform(self.data[columns])
        
        self._scaled_columns = columns
        self._log_operation("scale_features", f"Method: {method}, Columns: {len(columns)}")
        
        return self
    
    def prepare_for_modeling(
        self,
        target_column: str,
        test_size: float = 0.2,
        random_state: int = 42,
        stratify: bool = False,
        scale: bool = True,
        scale_method: str = 'standard'
    ) -> Tuple[pd.DataFrame, pd.DataFrame, pd.Series, pd.Series]:
        """
        Prepare data for model training with train-test split.
        
        Args:
            target_column: Name of the target variable
            test_size: Proportion of data for testing
            random_state: Random seed for reproducibility
            stratify: Whether to stratify split by target (for classification)
            scale: Whether to scale features
            scale_method: Scaling method if scale=True
            
        Returns:
            Tuple of (X_train, X_test, y_train, y_test)
        """
        if target_column not in self.data.columns:
            raise ValueError(f"Target column '{target_column}' not found")
        
        # Separate features and target
        X = self.data.drop(columns=[target_column])
        y = self.data[target_column]
        
        # Keep only numeric columns for X
        X = X.select_dtypes(include=[np.number])
        
        # Handle any remaining NaN values
        X = X.fillna(X.median())
        
        # Split the data
        stratify_param = y if stratify else None
        X_train, X_test, y_train, y_test = train_test_split(
            X, y,
            test_size=test_size,
            random_state=random_state,
            stratify=stratify_param
        )
        
        # Scale if requested
        if scale:
            if scale_method == 'standard':
                self.scaler = StandardScaler()
            elif scale_method == 'minmax':
                self.scaler = MinMaxScaler()
            elif scale_method == 'robust':
                self.scaler = RobustScaler()
            
            X_train_scaled = pd.DataFrame(
                self.scaler.fit_transform(X_train),
                columns=X_train.columns,
                index=X_train.index
            )
            X_test_scaled = pd.DataFrame(
                self.scaler.transform(X_test),
                columns=X_test.columns,
                index=X_test.index
            )
            
            self._scaled_columns = X_train.columns.tolist()
            
            self._log_operation(
                "prepare_for_modeling",
                f"Target: {target_column}, Train: {len(X_train)}, Test: {len(X_test)}, Scaled: {scale}"
            )
            
            return X_train_scaled, X_test_scaled, y_train, y_test
        
        self._log_operation(
            "prepare_for_modeling",
            f"Target: {target_column}, Train: {len(X_train)}, Test: {len(X_test)}, Scaled: {scale}"
        )
        
        return X_train, X_test, y_train, y_test
    
    def get_feature_names(self) -> List[str]:
        """
        Get list of all current feature names.
        
        Returns:
            List of feature column names
        """
        return self.data.columns.tolist()
    
    def get_numeric_features(self) -> List[str]:
        """
        Get list of numeric feature names.
        
        Returns:
            List of numeric column names
        """
        return self.data.select_dtypes(include=[np.number]).columns.tolist()
    
    def get_transformed_data(self) -> pd.DataFrame:
        """
        Get the transformed dataset.
        
        Returns:
            pd.DataFrame: The transformed dataset
        """
        return self.data.copy()
    
    def get_feature_report(self) -> pd.DataFrame:
        """
        Get a report of all feature engineering operations.
        
        Returns:
            pd.DataFrame: Report of operations
        """
        if not self.feature_log:
            print("No feature engineering operations performed yet.")
            return pd.DataFrame()
        
        report = pd.DataFrame(self.feature_log)
        
        # Add summary
        original_features = len(self._original_data.columns)
        current_features = len(self.data.columns)
        
        summary = {
            "operation": "SUMMARY",
            "details": f"Original features: {original_features} → Current: {current_features}",
            "timestamp": pd.Timestamp.now()
        }
        report = pd.concat([report, pd.DataFrame([summary])], ignore_index=True)
        
        return report
    
    def _log_operation(self, operation: str, details: str):
        """Log a feature engineering operation."""
        self.feature_log.append({
            "operation": operation,
            "details": details,
            "timestamp": pd.Timestamp.now()
        })
        print(f"✓ {operation}: {details}")
    
    def __repr__(self) -> str:
        """String representation of the FeatureEngineer."""
        return f"FeatureEngineer(features={len(self.data.columns)}, scaled={len(self._scaled_columns)})"
