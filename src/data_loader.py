"""
Data Loader Module
==================

This module provides the DataLoader class for loading, inspecting, and 
performing initial analysis of datasets.

Classes:
    DataLoader: Main class for data loading operations
"""

import pandas as pd
import numpy as np
from pathlib import Path
from typing import Optional, Union, List, Dict, Any


class DataLoader:
    """
    A class for loading and inspecting datasets.
    
    This class provides methods to load CSV files, inspect data structure,
    generate summary statistics, and identify data quality issues.
    
    Attributes:
        data (pd.DataFrame): The loaded dataset
        filepath (Path): Path to the loaded file
        
    Example:
        >>> loader = DataLoader()
        >>> df = loader.load_csv('data/raw/dataset.csv')
        >>> loader.get_summary()
    """
    
    def __init__(self):
        """Initialize the DataLoader with empty data."""
        self.data: Optional[pd.DataFrame] = None
        self.filepath: Optional[Path] = None
        self._original_shape: Optional[tuple] = None
    
    def load_csv(
        self,
        filepath: Union[str, Path],
        **kwargs
    ) -> pd.DataFrame:
        """
        Load a CSV file into a pandas DataFrame.
        
        Args:
            filepath: Path to the CSV file
            **kwargs: Additional arguments passed to pd.read_csv()
            
        Returns:
            pd.DataFrame: Loaded dataset
            
        Raises:
            FileNotFoundError: If the file doesn't exist
            pd.errors.EmptyDataError: If the file is empty
        """
        self.filepath = Path(filepath)
        
        if not self.filepath.exists():
            raise FileNotFoundError(f"File not found: {self.filepath}")
        
        self.data = pd.read_csv(self.filepath, **kwargs)
        self._original_shape = self.data.shape
        
        print(f"✓ Loaded dataset: {self.filepath.name}")
        print(f"  Shape: {self.data.shape[0]:,} rows × {self.data.shape[1]} columns")
        
        return self.data
    
    def load_excel(
        self,
        filepath: Union[str, Path],
        sheet_name: Union[str, int] = 0,
        **kwargs
    ) -> pd.DataFrame:
        """
        Load an Excel file into a pandas DataFrame.
        
        Args:
            filepath: Path to the Excel file
            sheet_name: Name or index of the sheet to load
            **kwargs: Additional arguments passed to pd.read_excel()
            
        Returns:
            pd.DataFrame: Loaded dataset
        """
        self.filepath = Path(filepath)
        
        if not self.filepath.exists():
            raise FileNotFoundError(f"File not found: {self.filepath}")
        
        self.data = pd.read_excel(self.filepath, sheet_name=sheet_name, **kwargs)
        self._original_shape = self.data.shape
        
        print(f"✓ Loaded dataset: {self.filepath.name}")
        print(f"  Shape: {self.data.shape[0]:,} rows × {self.data.shape[1]} columns")
        
        return self.data
    
    def get_info(self) -> Dict[str, Any]:
        """
        Get comprehensive information about the dataset.
        
        Returns:
            Dict containing dataset information including shape, dtypes,
            memory usage, and column details.
        """
        self._check_data_loaded()
        
        info = {
            "shape": self.data.shape,
            "columns": list(self.data.columns),
            "dtypes": self.data.dtypes.to_dict(),
            "memory_usage_mb": self.data.memory_usage(deep=True).sum() / 1024**2,
            "numeric_columns": list(self.data.select_dtypes(include=[np.number]).columns),
            "categorical_columns": list(self.data.select_dtypes(include=['object', 'category']).columns),
            "datetime_columns": list(self.data.select_dtypes(include=['datetime64']).columns),
        }
        
        return info
    
    def get_summary(self, include_stats: bool = True) -> pd.DataFrame:
        """
        Generate a summary of all columns including data types and missing values.
        
        Args:
            include_stats: Whether to include basic statistics for numeric columns
            
        Returns:
            pd.DataFrame: Summary table with column information
        """
        self._check_data_loaded()
        
        summary_data = []
        
        for col in self.data.columns:
            col_data = self.data[col]
            
            row = {
                "Column": col,
                "Data Type": str(col_data.dtype),
                "Non-Null Count": col_data.notna().sum(),
                "Null Count": col_data.isna().sum(),
                "Null %": round(col_data.isna().sum() / len(col_data) * 100, 2),
                "Unique Values": col_data.nunique(),
                "Sample Values": str(col_data.dropna().head(3).tolist())[:50],
            }
            
            # Add statistics for numeric columns
            if include_stats and np.issubdtype(col_data.dtype, np.number):
                row["Min"] = col_data.min()
                row["Max"] = col_data.max()
                row["Mean"] = round(col_data.mean(), 2)
                row["Std"] = round(col_data.std(), 2)
            
            summary_data.append(row)
        
        summary_df = pd.DataFrame(summary_data)
        return summary_df
    
    def get_missing_summary(self) -> pd.DataFrame:
        """
        Get a detailed summary of missing values in the dataset.
        
        Returns:
            pd.DataFrame: Summary of missing values by column
        """
        self._check_data_loaded()
        
        missing_data = []
        
        for col in self.data.columns:
            missing_count = self.data[col].isna().sum()
            if missing_count > 0:
                missing_data.append({
                    "Column": col,
                    "Missing Count": missing_count,
                    "Missing %": round(missing_count / len(self.data) * 100, 2),
                    "Data Type": str(self.data[col].dtype),
                })
        
        if not missing_data:
            print("✓ No missing values found in the dataset")
            return pd.DataFrame()
        
        missing_df = pd.DataFrame(missing_data)
        missing_df = missing_df.sort_values("Missing %", ascending=False).reset_index(drop=True)
        
        return missing_df
    
    def get_duplicates_summary(self) -> Dict[str, Any]:
        """
        Identify and summarize duplicate rows in the dataset.
        
        Returns:
            Dict containing duplicate row information
        """
        self._check_data_loaded()
        
        duplicates = self.data.duplicated()
        duplicate_count = duplicates.sum()
        
        summary = {
            "total_rows": len(self.data),
            "duplicate_rows": duplicate_count,
            "duplicate_percentage": round(duplicate_count / len(self.data) * 100, 2),
            "unique_rows": len(self.data) - duplicate_count,
        }
        
        if duplicate_count > 0:
            print(f"⚠ Found {duplicate_count:,} duplicate rows ({summary['duplicate_percentage']}%)")
        else:
            print("✓ No duplicate rows found")
        
        return summary
    
    def get_numeric_summary(self) -> pd.DataFrame:
        """
        Get detailed statistics for numeric columns.
        
        Returns:
            pd.DataFrame: Statistical summary of numeric columns
        """
        self._check_data_loaded()
        
        numeric_cols = self.data.select_dtypes(include=[np.number])
        
        if numeric_cols.empty:
            print("No numeric columns found in the dataset")
            return pd.DataFrame()
        
        return numeric_cols.describe().T
    
    def get_categorical_summary(self) -> pd.DataFrame:
        """
        Get summary statistics for categorical columns.
        
        Returns:
            pd.DataFrame: Summary of categorical columns
        """
        self._check_data_loaded()
        
        cat_cols = self.data.select_dtypes(include=['object', 'category'])
        
        if cat_cols.empty:
            print("No categorical columns found in the dataset")
            return pd.DataFrame()
        
        summary_data = []
        
        for col in cat_cols.columns:
            col_data = self.data[col]
            value_counts = col_data.value_counts()
            
            summary_data.append({
                "Column": col,
                "Unique Values": col_data.nunique(),
                "Most Frequent": value_counts.index[0] if len(value_counts) > 0 else None,
                "Most Frequent Count": value_counts.iloc[0] if len(value_counts) > 0 else 0,
                "Most Frequent %": round(value_counts.iloc[0] / len(col_data) * 100, 2) if len(value_counts) > 0 else 0,
                "Least Frequent": value_counts.index[-1] if len(value_counts) > 0 else None,
            })
        
        return pd.DataFrame(summary_data)
    
    def preview(self, n: int = 5, random: bool = False) -> pd.DataFrame:
        """
        Preview the dataset.
        
        Args:
            n: Number of rows to display
            random: If True, show random rows; otherwise show first n rows
            
        Returns:
            pd.DataFrame: Preview of the dataset
        """
        self._check_data_loaded()
        
        if random:
            return self.data.sample(n=min(n, len(self.data)))
        return self.data.head(n)
    
    def get_column_types(self) -> Dict[str, List[str]]:
        """
        Categorize columns by their data types.
        
        Returns:
            Dict mapping data type categories to column names
        """
        self._check_data_loaded()
        
        return {
            "numeric": list(self.data.select_dtypes(include=[np.number]).columns),
            "categorical": list(self.data.select_dtypes(include=['object', 'category']).columns),
            "datetime": list(self.data.select_dtypes(include=['datetime64']).columns),
            "boolean": list(self.data.select_dtypes(include=['bool']).columns),
        }
    
    def _check_data_loaded(self):
        """Check if data has been loaded."""
        if self.data is None:
            raise ValueError("No data loaded. Use load_csv() or load_excel() first.")
    
    def __repr__(self) -> str:
        """String representation of the DataLoader."""
        if self.data is None:
            return "DataLoader(data=None)"
        return f"DataLoader(shape={self.data.shape}, file='{self.filepath.name if self.filepath else 'N/A'}')"
