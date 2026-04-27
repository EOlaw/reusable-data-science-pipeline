# 🔬 Data Science Project Template

A **production-ready, reusable data science template** for machine learning projects. This template provides a modular, class-based Python architecture that can be adapted to any dataset with minimal modification.

---

## 📁 Project Structure

```
data_science_template/
├── config/
│   └── config.yaml           # Project configuration settings
├── data/
│   ├── raw/                  # Original, immutable data
│   └── processed/            # Cleaned, transformed data
├── models/                   # Saved models and artifacts
├── notebooks/
│   └── 01_complete_workflow.ipynb  # Full workflow demonstration
├── outputs/
│   ├── plots/               # Generated visualizations
│   └── reports/             # Evaluation reports
├── src/
│   ├── __init__.py          # Package initialization
│   ├── data_loader.py       # Data loading and inspection
│   ├── data_cleaner.py      # Data cleaning and preprocessing
│   ├── feature_engineer.py  # Feature engineering and transformation
│   ├── model_trainer.py     # Model training (classification & regression)
│   ├── model_evaluator.py   # Model evaluation and metrics
│   ├── model_explainer.py   # SHAP-based model explainability
│   ├── model_comparison.py  # Compare and rank multiple models
│   ├── visualization.py     # EDA and evaluation plots
│   └── utils.py             # Utilities for saving/loading models
└── requirements.txt         # Project dependencies
```

---

## 🚀 Quick Start

### 1. Installation

```bash
# Clone or download this template
cd data_science_template

# Create virtual environment (recommended)
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
```

### 2. Basic Usage

```python
from src.data_loader import DataLoader
from src.data_cleaner import DataCleaner
from src.feature_engineer import FeatureEngineer
from src.model_trainer import ModelTrainer
from src.model_evaluator import ModelEvaluator
from src.visualization import Visualizer
from src.utils import ModelUtils

# Load data
loader = DataLoader()
df = loader.load_csv('data/raw/your_dataset.csv')

# Clean data
cleaner = DataCleaner(df)
cleaner.handle_missing_values(strategy='median')
cleaner.handle_outliers(method='iqr', action='clip')
df_clean = cleaner.get_cleaned_data()

# Feature engineering
fe = FeatureEngineer(df_clean)
fe.add_log_transform(['income'])
fe.encode_categorical(['category'], method='onehot')
X_train, X_test, y_train, y_test = fe.prepare_for_modeling('target')

# Train models
trainer = ModelTrainer(task_type='classification')
trainer.train_multiple_models(X_train, y_train)

# Evaluate
evaluator = ModelEvaluator(task_type='classification')
metrics = evaluator.evaluate(y_test, trainer.predict(X_test))
evaluator.print_report()

# Save model
utils = ModelUtils()
utils.save_model(trainer.get_model('random_forest'), 'best_model', scaler=fe.scaler)
```

---

## 📦 Module Reference

### DataLoader
Load and inspect datasets with comprehensive summary statistics.

```python
loader = DataLoader()
df = loader.load_csv('data.csv')

loader.get_info()              # Dataset information
loader.get_summary()           # Column-by-column summary
loader.get_missing_summary()   # Missing value analysis
loader.get_numeric_summary()   # Numeric column statistics
loader.get_categorical_summary()  # Categorical column statistics
```

### DataCleaner
Clean and preprocess data with method chaining.

```python
cleaner = DataCleaner(df)

# Method chaining support
cleaner\
    .clean_column_names()\
    .handle_missing_values(strategy='median')\
    .handle_outliers(method='iqr', action='clip')\
    .remove_duplicates()\
    .reset_index()

df_clean = cleaner.get_cleaned_data()
cleaner.get_cleaning_report()  # View all operations
```

**Missing Value Strategies:** `'drop'`, `'mean'`, `'median'`, `'mode'`, `'constant'`, `'ffill'`, `'bfill'`

**Outlier Methods:** `'iqr'`, `'zscore'`, `'clip'`

### FeatureEngineer
Transform features and prepare data for modeling.

```python
fe = FeatureEngineer(df)

# Transformations
fe.add_log_transform(['income'])
fe.add_sqrt_transform(['count'])
fe.add_power_transform(['value'], power=2)
fe.add_binned_feature('age', bins=5)

# Custom features
fe.add_bmi_category('bmi')
fe.add_age_group('age')
fe.add_custom_feature('ratio', lambda df: df['a'] / df['b'])

# Interaction features
fe.add_interaction_features([('x', 'y')], operations=['multiply', 'divide'])

# Encoding
fe.encode_categorical(['category'], method='onehot')  # or 'label', 'frequency'

# Prepare for modeling
X_train, X_test, y_train, y_test = fe.prepare_for_modeling(
    target_column='target',
    test_size=0.2,
    stratify=True,
    scale=True,
    scale_method='standard'  # or 'minmax', 'robust'
)
```

### ModelTrainer
Train classification and regression models.

```python
# Classification
trainer = ModelTrainer(task_type='classification')

# Available models
trainer.get_available_models()
# ['logistic_regression', 'random_forest', 'gradient_boosting', 
#  'xgboost', 'lightgbm', 'decision_tree', 'knn', 'svm', 'naive_bayes']

# Train single model
trainer.train_model('random_forest', X_train, y_train)

# Train multiple models
trainer.train_multiple_models(X_train, y_train, models=['rf', 'xgboost'])

# Hyperparameter tuning
best_model, best_params = trainer.tune_hyperparameters(
    'random_forest', X_train, y_train,
    param_grid={'n_estimators': [100, 200], 'max_depth': [5, 10]}
)

# Predictions
predictions = trainer.predict(X_test)
probabilities = trainer.predict_proba(X_test)

# Feature importance
trainer.get_feature_importance('random_forest')
```

### ModelEvaluator
Evaluate model performance with detailed metrics.

```python
evaluator = ModelEvaluator(task_type='classification')

# Evaluate
metrics = evaluator.evaluate(y_true, y_pred, y_proba, model_name='rf')
evaluator.print_report()

# Classification specific
evaluator.get_confusion_matrix(normalize=True)
evaluator.get_classification_report()
evaluator.get_roc_curve_data()
evaluator.get_precision_recall_curve_data()

# Regression specific
evaluator = ModelEvaluator(task_type='regression')
metrics = evaluator.evaluate(y_true, y_pred)
evaluator.get_residuals()

# Compare multiple models
evaluator.compare_models()
```

**Classification Metrics:** Accuracy, Precision, Recall, F1, ROC-AUC, Log Loss

**Regression Metrics:** RMSE, MAE, R², MAPE, Explained Variance

### ModelExplainer
SHAP-based model interpretation.

```python
explainer = ModelExplainer(model, X_train, feature_names)

# Calculate SHAP values
shap_values = explainer.calculate_shap_values(X_test)

# Feature importance
explainer.get_feature_importance()

# Plots
explainer.plot_summary(plot_type='bar')      # Bar chart
explainer.plot_summary(plot_type='beeswarm') # Beeswarm plot
explainer.plot_waterfall(sample_index=0)     # Single prediction
explainer.plot_dependence('feature_name')    # Feature dependence
explainer.plot_force(sample_index=0)         # Force plot

# Explain single prediction
explainer.explain_prediction(sample_index=0, top_n=10)
```

### ModelComparison
Compare and rank multiple models.

```python
comparer = ModelComparison(task_type='classification')

# Add models
comparer.add_models({'rf': rf_model, 'xgb': xgb_model})

# Compare on test set
results = comparer.compare(X_test, y_test, X_train, y_train)
comparer.print_summary()

# Get best model
best_name, best_model = comparer.get_best_model()

# Visualizations
comparer.plot_comparison()
comparer.plot_metric_comparison('accuracy')
comparer.plot_radar()
```

### Visualizer
Create EDA and evaluation plots.

```python
viz = Visualizer(style='whitegrid', figsize=(10, 6))

# Distribution plots
viz.plot_distribution(df, 'column', hue='target')
viz.plot_distributions_grid(df, n_cols=4)

# Correlation
viz.plot_correlation_heatmap(df)

# Categorical
viz.plot_countplot(df, 'category', hue='target')
viz.plot_boxplot(df, 'value', by='category')

# Relationships
viz.plot_scatter(df, x='x', y='y', hue='category')
viz.plot_pairplot(df, hue='target')

# Model evaluation
viz.plot_confusion_matrix(y_true, y_pred)
viz.plot_roc_curve(y_true, y_proba)
viz.plot_precision_recall_curve(y_true, y_proba)
viz.plot_residuals(y_true, y_pred)
viz.plot_actual_vs_predicted(y_true, y_pred)
viz.plot_feature_importance(importance_df)

# Generate EDA report
viz.create_eda_report(df, target='target', output_dir='outputs/plots')
```

### ModelUtils
Save, load, and manage models.

```python
utils = ModelUtils(models_dir='models/')

# Save model with artifacts
utils.save_model(
    model=trained_model,
    model_name='best_classifier',
    scaler=scaler,
    feature_names=feature_names,
    metadata={'accuracy': 0.95}
)

# Load model
model, scaler, encoders, metadata = utils.load_model('best_classifier')

# Predict on new data
predictions = utils.predict_new_data('best_classifier', new_data)

# Manage models
utils.list_saved_models()
utils.export_model_report('best_classifier')
utils.delete_model('old_model')

# Create prediction template
ModelUtils.create_sample_prediction_template(feature_names, 'template.csv')
```

---

## 🔧 Configuration

Edit `config/config.yaml` to customize project settings:

```yaml
paths:
  raw_data: "data/raw"
  models: "models"
  plots: "outputs/plots"

data_processing:
  test_size: 0.2
  random_state: 42

model_training:
  cross_validation_folds: 5

visualization:
  figure_size: [10, 6]
  style: "whitegrid"
```

---

## 📊 Supported Models

**Classification:**
- Logistic Regression
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM
- Decision Tree
- K-Nearest Neighbors
- Support Vector Machine
- Naive Bayes
- AdaBoost

**Regression:**
- Linear Regression
- Ridge Regression
- Lasso Regression
- Elastic Net
- Random Forest
- Gradient Boosting
- XGBoost
- LightGBM
- Decision Tree
- K-Nearest Neighbors
- Support Vector Regression
- AdaBoost

---

## 📈 Workflow Example

See `notebooks/01_complete_workflow.ipynb` for a full demonstration including:

1. **Data Loading** - Load and inspect CSV data
2. **Data Cleaning** - Handle missing values, outliers, duplicates
3. **EDA** - Generate distribution plots, correlation heatmaps
4. **Feature Engineering** - Create new features, encode categoricals
5. **Model Training** - Train multiple models with cross-validation
6. **Evaluation** - Compare models with multiple metrics
7. **Explainability** - SHAP analysis for model interpretation
8. **Deployment** - Save models for production use
9. **Prediction** - Load models and predict on new data

---

## 🛠️ Adapting to Your Dataset

1. **Place your data** in `data/raw/`

2. **Update the notebook** to load your file:
   ```python
   df = loader.load_csv('data/raw/your_data.csv')
   ```

3. **Modify feature engineering** based on your features:
   ```python
   fe.add_log_transform(['your_skewed_columns'])
   fe.encode_categorical(['your_categorical_columns'])
   ```

4. **Set your target column**:
   ```python
   X_train, X_test, y_train, y_test = fe.prepare_for_modeling('your_target')
   ```

5. **Choose task type**:
   ```python
   trainer = ModelTrainer(task_type='classification')  # or 'regression'
   ```

---

## 📝 License

This template is provided as-is for educational and commercial use.

---

---

## 🌐 Web Application

The template includes a full-stack web application that provides a browser-based interface to all data science functionality.

### Starting the Web App

```bash
# Install dependencies
pip install -r requirements.txt

# Start the Flask server
python app.py

# Open in browser
# http://localhost:5000
```

### Web App Features

The web interface provides an 8-step workflow with visual feedback at each stage:

**Step 1: Upload Data** - Drag-and-drop CSV/Excel files with instant preview

**Step 2: Explore** - Generate visualizations including distribution plots, correlation heatmaps, scatter plots, and box plots

**Step 3: Clean Data** - Handle missing values (median/mean/mode/drop), detect outliers (IQR/Z-score), remove duplicates, and standardize column names

**Step 4: Feature Engineering** - Apply log/sqrt transformations, encode categorical variables (one-hot/label/frequency), and prepare train-test splits

**Step 5: Train Models** - Select from 10+ algorithms and train with cross-validation

**Step 6: Evaluate** - Compare models with comprehensive metrics, confusion matrices, and ROC curves

**Step 7: Explain** - Generate SHAP-based feature importance plots and explanations

**Step 8: Predict** - Make predictions on new data and save models for deployment

### API Endpoints

The Flask backend exposes RESTful API endpoints that JavaScript calls:

| Endpoint | Method | Description |
|----------|--------|-------------|
| `/api/upload` | POST | Upload CSV/Excel file |
| `/api/data/info` | GET | Get dataset information |
| `/api/data/statistics` | GET | Get detailed statistics |
| `/api/clean` | POST | Clean data with options |
| `/api/features/engineer` | POST | Apply feature engineering |
| `/api/prepare` | POST | Prepare train/test split |
| `/api/train` | POST | Train selected models |
| `/api/evaluate` | POST | Evaluate models on test set |
| `/api/explain` | POST | Generate SHAP explanations |
| `/api/visualize` | POST | Generate visualizations |
| `/api/predict` | POST | Make predictions |
| `/api/save_model` | POST | Save trained model |
| `/api/models` | GET | List saved models |

### Architecture

```
┌─────────────────────────────────────────────────────────────┐
│                    Web Browser (Frontend)                    │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  HTML/CSS/JavaScript (webapp/templates, static/)     │   │
│  │  - Modern responsive UI                              │   │
│  │  - Drag-and-drop upload                              │   │
│  │  - Interactive visualizations                        │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ HTTP/JSON API Calls
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                    Flask Backend (app.py)                    │
│  ┌─────────────────────────────────────────────────────┐   │
│  │  REST API Endpoints                                  │   │
│  │  - Session management                                │   │
│  │  - File handling                                     │   │
│  │  - Request/response processing                       │   │
│  └─────────────────────────────────────────────────────┘   │
└─────────────────────────────────────────────────────────────┘
                              │
                              │ Function Calls
                              ▼
┌─────────────────────────────────────────────────────────────┐
│                Python Modules (src/)                         │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐        │
│  │ DataLoader   │ │ DataCleaner  │ │FeatureEngineer│       │
│  └──────────────┘ └──────────────┘ └──────────────┘        │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐        │
│  │ ModelTrainer │ │ModelEvaluator│ │ModelExplainer│        │
│  └──────────────┘ └──────────────┘ └──────────────┘        │
│  ┌──────────────┐ ┌──────────────┐ ┌──────────────┐        │
│  │ModelComparison│ │ Visualizer  │ │  ModelUtils  │        │
│  └──────────────┘ └──────────────┘ └──────────────┘        │
└─────────────────────────────────────────────────────────────┘
```

---

## 🤝 Contributing

Contributions are welcome. Please feel free to submit issues and pull requests to improve this template.
