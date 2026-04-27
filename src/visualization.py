"""
Visualization Module
====================

This module provides the Visualizer class for creating exploratory data
analysis (EDA) plots and model evaluation visualizations.

Classes:
    Visualizer: Main class for visualization operations
"""

import pandas as pd
import numpy as np
from typing import Optional, Union, List, Dict, Tuple
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
import warnings
warnings.filterwarnings('ignore')


class Visualizer:
    """
    A class for creating data visualizations.
    
    This class provides methods for EDA plots (distributions, correlations,
    relationships) and model evaluation plots (confusion matrix, ROC curves).
    
    Attributes:
        style (str): Seaborn style to use
        figsize (tuple): Default figure size
        palette (str): Color palette
        
    Example:
        >>> viz = Visualizer()
        >>> viz.plot_distribution(df, 'age')
        >>> viz.plot_correlation_heatmap(df)
    """
    
    def __init__(
        self,
        style: str = 'whitegrid',
        figsize: tuple = (10, 6),
        palette: str = 'viridis',
        dpi: int = 100
    ):
        """
        Initialize the Visualizer.
        
        Args:
            style: Seaborn style ('whitegrid', 'darkgrid', 'white', 'dark')
            figsize: Default figure size (width, height)
            palette: Color palette name
            dpi: Figure DPI for saving
        """
        self.style = style
        self.figsize = figsize
        self.palette = palette
        self.dpi = dpi
        
        # Set default style
        sns.set_style(style)
        sns.set_palette(palette)
    
    def plot_distribution(
        self,
        data: pd.DataFrame,
        column: str,
        hue: Optional[str] = None,
        bins: int = 30,
        kde: bool = True,
        title: Optional[str] = None,
        save_path: Optional[str] = None,
        figsize: Optional[tuple] = None
    ):
        """
        Plot distribution of a numeric column.
        
        Args:
            data: DataFrame containing the data
            column: Column name to plot
            hue: Optional column for color grouping
            bins: Number of histogram bins
            kde: Whether to show KDE curve
            title: Plot title
            save_path: Path to save the plot
            figsize: Custom figure size
        """
        fig, ax = plt.subplots(figsize=figsize or self.figsize)
        
        if hue:
            for label in data[hue].unique():
                subset = data[data[hue] == label][column]
                sns.histplot(subset, bins=bins, kde=kde, label=str(label), alpha=0.6, ax=ax)
            ax.legend(title=hue)
        else:
            sns.histplot(data[column], bins=bins, kde=kde, ax=ax)
        
        ax.set_xlabel(column, fontsize=12)
        ax.set_ylabel('Frequency', fontsize=12)
        ax.set_title(title or f'Distribution of {column}', fontsize=14, fontweight='bold')
        
        # Add statistics annotation
        stats_text = f'Mean: {data[column].mean():.2f}\nMedian: {data[column].median():.2f}\nStd: {data[column].std():.2f}'
        ax.text(0.98, 0.98, stats_text, transform=ax.transAxes, fontsize=10,
                verticalalignment='top', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_distributions_grid(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        n_cols: int = 3,
        bins: int = 30,
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot distributions for multiple columns in a grid.
        
        Args:
            data: DataFrame containing the data
            columns: List of columns to plot (None = all numeric)
            n_cols: Number of columns in the grid
            bins: Number of histogram bins
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()
        
        n_plots = len(columns)
        n_rows = (n_plots + n_cols - 1) // n_cols
        
        figsize = figsize or (4 * n_cols, 3 * n_rows)
        fig, axes = plt.subplots(n_rows, n_cols, figsize=figsize)
        axes = np.array(axes).flatten()
        
        for idx, col in enumerate(columns):
            sns.histplot(data[col], bins=bins, kde=True, ax=axes[idx])
            axes[idx].set_title(col, fontsize=10)
            axes[idx].tick_params(labelsize=8)
        
        # Hide empty subplots
        for idx in range(n_plots, len(axes)):
            axes[idx].set_visible(False)
        
        plt.suptitle('Feature Distributions', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_correlation_heatmap(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        method: str = 'pearson',
        annot: bool = True,
        cmap: str = 'RdBu_r',
        mask_upper: bool = True,
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot correlation heatmap.
        
        Args:
            data: DataFrame containing the data
            columns: Columns to include (None = all numeric)
            method: Correlation method ('pearson', 'spearman', 'kendall')
            annot: Whether to show correlation values
            cmap: Color map
            mask_upper: Whether to mask upper triangle
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        if columns is None:
            numeric_data = data.select_dtypes(include=[np.number])
        else:
            numeric_data = data[columns]
        
        corr_matrix = numeric_data.corr(method=method)
        
        # Create mask for upper triangle
        mask = None
        if mask_upper:
            mask = np.triu(np.ones_like(corr_matrix, dtype=bool))
        
        # Adjust figure size based on number of features
        n_features = len(corr_matrix.columns)
        figsize = figsize or (max(10, n_features * 0.8), max(8, n_features * 0.6))
        
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(
            corr_matrix,
            mask=mask,
            annot=annot,
            fmt='.2f',
            cmap=cmap,
            center=0,
            square=True,
            linewidths=0.5,
            cbar_kws={'shrink': 0.8},
            ax=ax,
            annot_kws={'size': 8}
        )
        
        ax.set_title(f'Correlation Heatmap ({method.capitalize()})', fontsize=14, fontweight='bold')
        plt.xticks(rotation=45, ha='right')
        plt.yticks(rotation=0)
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_scatter(
        self,
        data: pd.DataFrame,
        x: str,
        y: str,
        hue: Optional[str] = None,
        size: Optional[str] = None,
        alpha: float = 0.7,
        title: Optional[str] = None,
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Create scatter plot of two variables.
        
        Args:
            data: DataFrame containing the data
            x: Column name for x-axis
            y: Column name for y-axis
            hue: Optional column for color coding
            size: Optional column for point sizes
            alpha: Point transparency
            title: Plot title
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=figsize or self.figsize)
        
        scatter_kwargs = {'alpha': alpha, 'ax': ax}
        if hue:
            scatter_kwargs['hue'] = hue
        if size:
            scatter_kwargs['size'] = size
        
        sns.scatterplot(data=data, x=x, y=y, **scatter_kwargs)
        
        ax.set_xlabel(x, fontsize=12)
        ax.set_ylabel(y, fontsize=12)
        ax.set_title(title or f'{y} vs {x}', fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_boxplot(
        self,
        data: pd.DataFrame,
        column: str,
        by: Optional[str] = None,
        orient: str = 'v',
        title: Optional[str] = None,
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Create boxplot.
        
        Args:
            data: DataFrame containing the data
            column: Column to plot
            by: Optional grouping column
            orient: Orientation ('v' for vertical, 'h' for horizontal)
            title: Plot title
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=figsize or self.figsize)
        
        if by:
            if orient == 'h':
                sns.boxplot(data=data, y=by, x=column, ax=ax)
            else:
                sns.boxplot(data=data, x=by, y=column, ax=ax)
        else:
            if orient == 'h':
                sns.boxplot(x=data[column], ax=ax)
            else:
                sns.boxplot(y=data[column], ax=ax)
        
        ax.set_title(title or f'Boxplot of {column}', fontsize=14, fontweight='bold')
        
        if by and orient == 'v':
            plt.xticks(rotation=45, ha='right')
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_countplot(
        self,
        data: pd.DataFrame,
        column: str,
        hue: Optional[str] = None,
        order: Optional[List] = None,
        title: Optional[str] = None,
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Create count plot for categorical variable.
        
        Args:
            data: DataFrame containing the data
            column: Column to plot
            hue: Optional column for color grouping
            order: Order of categories
            title: Plot title
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=figsize or self.figsize)
        
        if order is None:
            order = data[column].value_counts().index.tolist()
        
        sns.countplot(data=data, x=column, hue=hue, order=order, ax=ax)
        
        ax.set_xlabel(column, fontsize=12)
        ax.set_ylabel('Count', fontsize=12)
        ax.set_title(title or f'Count of {column}', fontsize=14, fontweight='bold')
        
        # Add count labels on bars
        for p in ax.patches:
            ax.annotate(f'{int(p.get_height())}',
                       (p.get_x() + p.get_width() / 2., p.get_height()),
                       ha='center', va='bottom', fontsize=9)
        
        plt.xticks(rotation=45, ha='right')
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_pairplot(
        self,
        data: pd.DataFrame,
        columns: Optional[List[str]] = None,
        hue: Optional[str] = None,
        diag_kind: str = 'kde',
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Create pairplot of multiple variables.
        
        Args:
            data: DataFrame containing the data
            columns: Columns to include (None = all numeric, max 5)
            hue: Optional column for color coding
            diag_kind: Type of diagonal plots ('kde', 'hist')
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        if columns is None:
            columns = data.select_dtypes(include=[np.number]).columns.tolist()[:5]
        
        plot_data = data[columns + ([hue] if hue and hue not in columns else [])]
        
        g = sns.pairplot(
            plot_data,
            hue=hue,
            diag_kind=diag_kind,
            corner=True,
            height=2.5
        )
        
        g.fig.suptitle('Pairplot', fontsize=14, fontweight='bold', y=1.02)
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_confusion_matrix(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        labels: Optional[List[str]] = None,
        normalize: bool = False,
        cmap: str = 'Blues',
        title: str = 'Confusion Matrix',
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot confusion matrix.
        
        Args:
            y_true: True labels
            y_pred: Predicted labels
            labels: Class labels
            normalize: Whether to normalize values
            cmap: Color map
            title: Plot title
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        from sklearn.metrics import confusion_matrix
        
        cm = confusion_matrix(y_true, y_pred)
        
        if normalize:
            cm = cm.astype('float') / cm.sum(axis=1)[:, np.newaxis]
            fmt = '.2%'
        else:
            fmt = 'd'
        
        if labels is None:
            labels = np.unique(np.concatenate([y_true, y_pred]))
        
        figsize = figsize or (max(6, len(labels) * 1.5), max(5, len(labels) * 1.2))
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(
            cm,
            annot=True,
            fmt=fmt,
            cmap=cmap,
            xticklabels=labels,
            yticklabels=labels,
            ax=ax,
            cbar_kws={'shrink': 0.8}
        )
        
        ax.set_xlabel('Predicted', fontsize=12)
        ax.set_ylabel('Actual', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_roc_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        title: str = 'ROC Curve',
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot ROC curve.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            title: Plot title
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        from sklearn.metrics import roc_curve, roc_auc_score
        
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]
        
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc = roc_auc_score(y_true, y_proba)
        
        fig, ax = plt.subplots(figsize=figsize or self.figsize)
        
        ax.plot(fpr, tpr, 'b-', linewidth=2, label=f'ROC (AUC = {auc:.4f})')
        ax.plot([0, 1], [0, 1], 'r--', linewidth=1, label='Random Classifier')
        ax.fill_between(fpr, tpr, alpha=0.2)
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='lower right', fontsize=10)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_precision_recall_curve(
        self,
        y_true: np.ndarray,
        y_proba: np.ndarray,
        title: str = 'Precision-Recall Curve',
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot Precision-Recall curve.
        
        Args:
            y_true: True labels
            y_proba: Prediction probabilities
            title: Plot title
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        from sklearn.metrics import precision_recall_curve, average_precision_score
        
        if y_proba.ndim > 1:
            y_proba = y_proba[:, 1]
        
        precision, recall, _ = precision_recall_curve(y_true, y_proba)
        avg_precision = average_precision_score(y_true, y_proba)
        
        fig, ax = plt.subplots(figsize=figsize or self.figsize)
        
        ax.plot(recall, precision, 'b-', linewidth=2, 
                label=f'PR Curve (AP = {avg_precision:.4f})')
        ax.fill_between(recall, precision, alpha=0.2)
        
        ax.set_xlabel('Recall', fontsize=12)
        ax.set_ylabel('Precision', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='lower left', fontsize=10)
        ax.set_xlim([0, 1])
        ax.set_ylim([0, 1.05])
        ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_residuals(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot residual analysis for regression.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        residuals = y_true - y_pred
        
        figsize = figsize or (14, 5)
        fig, axes = plt.subplots(1, 3, figsize=figsize)
        
        # Residuals vs Predicted
        axes[0].scatter(y_pred, residuals, alpha=0.5)
        axes[0].axhline(y=0, color='r', linestyle='--')
        axes[0].set_xlabel('Predicted Values', fontsize=11)
        axes[0].set_ylabel('Residuals', fontsize=11)
        axes[0].set_title('Residuals vs Predicted', fontsize=12, fontweight='bold')
        
        # Residuals Distribution
        sns.histplot(residuals, kde=True, ax=axes[1])
        axes[1].axvline(x=0, color='r', linestyle='--')
        axes[1].set_xlabel('Residuals', fontsize=11)
        axes[1].set_title('Residuals Distribution', fontsize=12, fontweight='bold')
        
        # Q-Q Plot
        from scipy import stats
        stats.probplot(residuals, dist="norm", plot=axes[2])
        axes[2].set_title('Q-Q Plot', fontsize=12, fontweight='bold')
        
        plt.suptitle('Residual Analysis', fontsize=14, fontweight='bold', y=1.02)
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_actual_vs_predicted(
        self,
        y_true: np.ndarray,
        y_pred: np.ndarray,
        title: str = 'Actual vs Predicted',
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot actual vs predicted values for regression.
        
        Args:
            y_true: True values
            y_pred: Predicted values
            title: Plot title
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        fig, ax = plt.subplots(figsize=figsize or self.figsize)
        
        ax.scatter(y_true, y_pred, alpha=0.5)
        
        # Perfect prediction line
        min_val = min(np.min(y_true), np.min(y_pred))
        max_val = max(np.max(y_true), np.max(y_pred))
        ax.plot([min_val, max_val], [min_val, max_val], 'r--', linewidth=2, label='Perfect Prediction')
        
        ax.set_xlabel('Actual Values', fontsize=12)
        ax.set_ylabel('Predicted Values', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        ax.legend(loc='upper left')
        ax.grid(True, alpha=0.3)
        
        # Add R² annotation
        from sklearn.metrics import r2_score
        r2 = r2_score(y_true, y_pred)
        ax.text(0.95, 0.05, f'R² = {r2:.4f}', transform=ax.transAxes,
                fontsize=11, verticalalignment='bottom', horizontalalignment='right',
                bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def plot_feature_importance(
        self,
        importance_df: pd.DataFrame,
        top_n: int = 20,
        title: str = 'Feature Importance',
        figsize: Optional[tuple] = None,
        save_path: Optional[str] = None
    ):
        """
        Plot feature importance.
        
        Args:
            importance_df: DataFrame with 'feature' and 'importance' columns
            top_n: Number of top features to show
            title: Plot title
            figsize: Custom figure size
            save_path: Path to save the plot
        """
        plot_data = importance_df.head(top_n).sort_values('importance', ascending=True)
        
        figsize = figsize or (10, max(6, len(plot_data) * 0.3))
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(plot_data)))
        
        bars = ax.barh(plot_data['feature'], plot_data['importance'], color=colors)
        
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold')
        
        plt.tight_layout()
        self._save_and_show(save_path)
    
    def create_eda_report(
        self,
        data: pd.DataFrame,
        target: Optional[str] = None,
        output_dir: str = 'outputs/plots',
        prefix: str = 'eda'
    ):
        """
        Generate comprehensive EDA report with multiple plots.
        
        Args:
            data: DataFrame to analyze
            target: Optional target column for additional analysis
            output_dir: Directory to save plots
            prefix: Prefix for saved files
        """
        Path(output_dir).mkdir(parents=True, exist_ok=True)
        
        print(f"\n{'='*50}")
        print("Generating EDA Report")
        print(f"{'='*50}\n")
        
        # 1. Distribution plots for numeric columns
        numeric_cols = data.select_dtypes(include=[np.number]).columns.tolist()
        if numeric_cols:
            print("1. Creating distribution plots...")
            self.plot_distributions_grid(
                data, 
                columns=numeric_cols[:12],
                save_path=f"{output_dir}/{prefix}_distributions.png"
            )
        
        # 2. Correlation heatmap
        if len(numeric_cols) > 1:
            print("2. Creating correlation heatmap...")
            self.plot_correlation_heatmap(
                data,
                save_path=f"{output_dir}/{prefix}_correlation.png"
            )
        
        # 3. Countplots for categorical columns
        cat_cols = data.select_dtypes(include=['object', 'category']).columns.tolist()
        if cat_cols:
            print("3. Creating categorical plots...")
            for col in cat_cols[:5]:
                if data[col].nunique() <= 15:
                    self.plot_countplot(
                        data,
                        col,
                        save_path=f"{output_dir}/{prefix}_count_{col}.png"
                    )
        
        # 4. Target analysis if provided
        if target and target in data.columns:
            print("4. Creating target analysis...")
            if data[target].dtype in ['object', 'category'] or data[target].nunique() <= 10:
                self.plot_countplot(
                    data,
                    target,
                    title=f'Target Distribution: {target}',
                    save_path=f"{output_dir}/{prefix}_target.png"
                )
            else:
                self.plot_distribution(
                    data,
                    target,
                    title=f'Target Distribution: {target}',
                    save_path=f"{output_dir}/{prefix}_target.png"
                )
        
        print(f"\n✓ EDA report saved to {output_dir}/")
    
    def _save_and_show(self, save_path: Optional[str] = None):
        """Save plot if path provided, then show."""
        if save_path:
            Path(save_path).parent.mkdir(parents=True, exist_ok=True)
            plt.savefig(save_path, dpi=self.dpi, bbox_inches='tight')
            print(f"✓ Plot saved to {save_path}")
        plt.show()
    
    def __repr__(self) -> str:
        """String representation of the Visualizer."""
        return f"Visualizer(style='{self.style}', figsize={self.figsize})"
