"""
Data Cleaner Module
===================

This module provides the DataCleaner class for cleaning and preprocessing
datasets, including handling missing values, duplicates, and outliers.

Classes:
    DataCleaner: Main class for data cleaning operations
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Literal
from copy import deepcopy


class DataCleaner:
    """
    A class for cleaning and preprocessing datasets.
    
    This class provides methods to handle missing values, remove duplicates,
    detect and handle outliers, and perform various data transformations.
    
    Attributes:
        data (pd.DataFrame): The dataset being cleaned
        cleaning_log (List[Dict]): Log of all cleaning operations performed
        
    Example:
        >>> cleaner = DataCleaner(df)
        >>> cleaner.handle_missing_values(strategy='mean')
        >>> cleaner.remove_duplicates()
        >>> cleaned_df = cleaner.get_cleaned_data()
    """
    
    def __init__(self, data: pd.DataFrame):
        """
        Initialize the DataCleaner with a dataset.
        
        Args:
            data: The pandas DataFrame to clean
        """
        self.data = data.copy()
        self._original_data = data.copy()
        self._original_shape = data.shape
        self.cleaning_log: List[Dict] = []
    
    def handle_missing_values(
        self,
        strategy: Literal['drop', 'mean', 'median', 'mode', 'constant', 'ffill', 'bfill'] = 'drop',
        columns: Optional[List[str]] = None,
        fill_value: Optional[any] = None,
        threshold: float = 0.5
    ) -> 'DataCleaner':
        """
        Handle missing values in the dataset.
        
        Args:
            strategy: Strategy for handling missing values
                - 'drop': Drop rows with missing values
                - 'mean': Fill with column mean (numeric only)
                - 'median': Fill with column median (numeric only)
                - 'mode': Fill with column mode
                - 'constant': Fill with a constant value
                - 'ffill': Forward fill
                - 'bfill': Backward fill
            columns: Specific columns to process (None = all columns)
            fill_value: Value to use when strategy='constant'
            threshold: For 'drop', drop columns with more than this % missing
            
        Returns:
            self: For method chaining
        """
        initial_nulls = self.data.isna().sum().sum()
        target_cols = columns if columns else self.data.columns.tolist()
        
        # First, drop columns with too many missing values
        if strategy == 'drop' and threshold < 1.0:
            cols_to_drop = []
            for col in target_cols:
                missing_pct = self.data[col].isna().sum() / len(self.data)
                if missing_pct > threshold:
                    cols_to_drop.append(col)
            
            if cols_to_drop:
                self.data = self.data.drop(columns=cols_to_drop)
                target_cols = [c for c in target_cols if c not in cols_to_drop]
                self._log_operation(
                    "drop_columns",
                    f"Dropped {len(cols_to_drop)} columns with >{threshold*100}% missing: {cols_to_drop}"
                )
        
        # Handle remaining missing values
        for col in target_cols:
            if col not in self.data.columns:
                continue
                
            if self.data[col].isna().sum() == 0:
                continue
            
            if strategy == 'drop':
                self.data = self.data.dropna(subset=[col])
            
            elif strategy == 'mean':
                if np.issubdtype(self.data[col].dtype, np.number):
                    self.data[col] = self.data[col].fillna(self.data[col].mean())
                    
            elif strategy == 'median':
                if np.issubdtype(self.data[col].dtype, np.number):
                    self.data[col] = self.data[col].fillna(self.data[col].median())
                    
            elif strategy == 'mode':
                mode_val = self.data[col].mode()
                if len(mode_val) > 0:
                    self.data[col] = self.data[col].fillna(mode_val[0])
                    
            elif strategy == 'constant':
                self.data[col] = self.data[col].fillna(fill_value)
                
            elif strategy == 'ffill':
                self.data[col] = self.data[col].ffill()
                
            elif strategy == 'bfill':
                self.data[col] = self.data[col].bfill()
        
        final_nulls = self.data.isna().sum().sum()
        self._log_operation(
            "handle_missing",
            f"Strategy: {strategy}, Nulls reduced: {initial_nulls:,} → {final_nulls:,}"
        )
        
        return self
    
    def remove_duplicates(
        self,
        subset: Optional[List[str]] = None,
        keep: Literal['first', 'last', False] = 'first'
    ) -> 'DataCleaner':
        """
        Remove duplicate rows from the dataset.
        
        Args:
            subset: Columns to consider for identifying duplicates
            keep: Which duplicate to keep ('first', 'last', or False for none)
            
        Returns:
            self: For method chaining
        """
        initial_rows = len(self.data)
        self.data = self.data.drop_duplicates(subset=subset, keep=keep)
        removed_rows = initial_rows - len(self.data)
        
        self._log_operation(
            "remove_duplicates",
            f"Removed {removed_rows:,} duplicate rows"
        )
        
        return self
    
    def handle_outliers(
        self,
        columns: Optional[List[str]] = None,
        method: Literal['iqr', 'zscore', 'clip'] = 'iqr',
        threshold: float = 1.5,
        action: Literal['remove', 'clip', 'nan'] = 'clip'
    ) -> 'DataCleaner':
        """
        Detect and handle outliers in numeric columns.
        
        Args:
            columns: Columns to check for outliers (None = all numeric)
            method: Detection method
                - 'iqr': Interquartile Range method
                - 'zscore': Z-score method
                - 'clip': Clip to percentile bounds
            threshold: Threshold for detection (IQR multiplier or z-score)
            action: How to handle outliers
                - 'remove': Remove rows with outliers
                - 'clip': Clip outliers to bounds
                - 'nan': Replace outliers with NaN
                
        Returns:
            self: For method chaining
        """
        numeric_cols = self.data.select_dtypes(include=[np.number]).columns
        target_cols = columns if columns else numeric_cols.tolist()
        target_cols = [c for c in target_cols if c in numeric_cols]
        
        initial_rows = len(self.data)
        outliers_handled = 0
        
        for col in target_cols:
            col_data = self.data[col].dropna()
            
            if method == 'iqr':
                Q1 = col_data.quantile(0.25)
                Q3 = col_data.quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - threshold * IQR
                upper_bound = Q3 + threshold * IQR
                
            elif method == 'zscore':
                mean = col_data.mean()
                std = col_data.std()
                lower_bound = mean - threshold * std
                upper_bound = mean + threshold * std
                
            elif method == 'clip':
                lower_bound = col_data.quantile(0.01)
                upper_bound = col_data.quantile(0.99)
            
            # Identify outliers
            outlier_mask = (self.data[col] < lower_bound) | (self.data[col] > upper_bound)
            outlier_count = outlier_mask.sum()
            outliers_handled += outlier_count
            
            # Apply action
            if action == 'remove':
                self.data = self.data[~outlier_mask]
            elif action == 'clip':
                self.data[col] = self.data[col].clip(lower=lower_bound, upper=upper_bound)
            elif action == 'nan':
                self.data.loc[outlier_mask, col] = np.nan
        
        final_rows = len(self.data)
        
        self._log_operation(
            "handle_outliers",
            f"Method: {method}, Action: {action}, Outliers handled: {outliers_handled:,}, "
            f"Rows: {initial_rows:,} → {final_rows:,}"
        )
        
        return self
    
    def convert_dtypes(
        self,
        column_types: Optional[Dict[str, str]] = None,
        infer_objects: bool = True
    ) -> 'DataCleaner':
        """
        Convert column data types.
        
        Args:
            column_types: Dict mapping column names to target types
            infer_objects: Whether to infer better dtypes for object columns
            
        Returns:
            self: For method chaining
        """
        if infer_objects:
            self.data = self.data.infer_objects()
        
        if column_types:
            for col, dtype in column_types.items():
                if col in self.data.columns:
                    try:
                        if dtype == 'datetime':
                            self.data[col] = pd.to_datetime(self.data[col])
                        elif dtype == 'category':
                            self.data[col] = self.data[col].astype('category')
                        elif dtype == 'numeric':
                            self.data[col] = pd.to_numeric(self.data[col], errors='coerce')
                        else:
                            self.data[col] = self.data[col].astype(dtype)
                    except (ValueError, TypeError) as e:
                        print(f"Warning: Could not convert {col} to {dtype}: {e}")
        
        self._log_operation("convert_dtypes", f"Converted types: {column_types}")
        
        return self
    
    def drop_columns(self, columns: List[str]) -> 'DataCleaner':
        """
        Drop specified columns from the dataset.
        
        Args:
            columns: List of column names to drop
            
        Returns:
            self: For method chaining
        """
        existing_cols = [c for c in columns if c in self.data.columns]
        self.data = self.data.drop(columns=existing_cols)
        
        self._log_operation("drop_columns", f"Dropped columns: {existing_cols}")
        
        return self
    
    def rename_columns(self, column_mapping: Dict[str, str]) -> 'DataCleaner':
        """
        Rename columns in the dataset.
        
        Args:
            column_mapping: Dict mapping old names to new names
            
        Returns:
            self: For method chaining
        """
        self.data = self.data.rename(columns=column_mapping)
        self._log_operation("rename_columns", f"Renamed: {column_mapping}")
        
        return self
    
    def clean_column_names(self) -> 'DataCleaner':
        """
        Standardize column names (lowercase, replace spaces with underscores).
        
        Returns:
            self: For method chaining
        """
        original_cols = self.data.columns.tolist()
        
        self.data.columns = (
            self.data.columns
            .str.lower()
            .str.strip()
            .str.replace(' ', '_')
            .str.replace('[^a-z0-9_]', '', regex=True)
        )
        
        self._log_operation(
            "clean_column_names",
            f"Standardized {len(original_cols)} column names"
        )
        
        return self
    
    def filter_rows(
        self,
        condition: Union[str, pd.Series],
        keep: bool = True
    ) -> 'DataCleaner':
        """
        Filter rows based on a condition.
        
        Args:
            condition: Query string or boolean Series
            keep: If True, keep rows matching condition; else remove them
            
        Returns:
            self: For method chaining
        """
        initial_rows = len(self.data)
        
        if isinstance(condition, str):
            mask = self.data.eval(condition)
        else:
            mask = condition
        
        if not keep:
            mask = ~mask
        
        self.data = self.data[mask]
        
        self._log_operation(
            "filter_rows",
            f"Filtered rows: {initial_rows:,} → {len(self.data):,}"
        )
        
        return self
    
    def reset_index(self) -> 'DataCleaner':
        """
        Reset the DataFrame index.
        
        Returns:
            self: For method chaining
        """
        self.data = self.data.reset_index(drop=True)
        self._log_operation("reset_index", "Reset index")
        
        return self
    
    def get_cleaned_data(self) -> pd.DataFrame:
        """
        Get the cleaned dataset.
        
        Returns:
            pd.DataFrame: The cleaned dataset
        """
        return self.data.copy()
    
    def get_original_data(self) -> pd.DataFrame:
        """
        Get the original (unmodified) dataset.
        
        Returns:
            pd.DataFrame: The original dataset
        """
        return self._original_data.copy()
    
    def get_cleaning_report(self) -> pd.DataFrame:
        """
        Get a report of all cleaning operations performed.
        
        Returns:
            pd.DataFrame: Report of cleaning operations
        """
        if not self.cleaning_log:
            print("No cleaning operations performed yet.")
            return pd.DataFrame()
        
        report = pd.DataFrame(self.cleaning_log)
        
        # Add summary row
        summary = {
            "operation": "SUMMARY",
            "details": f"Original: {self._original_shape} → Final: {self.data.shape}",
            "timestamp": pd.Timestamp.now()
        }
        report = pd.concat([report, pd.DataFrame([summary])], ignore_index=True)
        
        return report
    
    def undo_all(self) -> 'DataCleaner':
        """
        Undo all cleaning operations and restore original data.
        
        Returns:
            self: For method chaining
        """
        self.data = self._original_data.copy()
        self.cleaning_log = []
        print("✓ Restored original data")
        
        return self
    
    def _log_operation(self, operation: str, details: str):
        """Log a cleaning operation."""
        self.cleaning_log.append({
            "operation": operation,
            "details": details,
            "timestamp": pd.Timestamp.now()
        })
        print(f"✓ {operation}: {details}")
    
    def __repr__(self) -> str:
        """String representation of the DataCleaner."""
        return f"DataCleaner(original_shape={self._original_shape}, current_shape={self.data.shape})"
