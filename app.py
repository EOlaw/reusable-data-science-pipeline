"""
Data Science Web Application
============================

A web-based interface for the Data Science Template.
Allows users to upload data and perform ML operations through a browser.

Run with: python app.py
Access at: http://localhost:3300
"""

import os
import sys
import uuid
import json
from datetime import datetime
from pathlib import Path

os.environ.setdefault('MPLCONFIGDIR', '/tmp/matplotlib')

from flask import Flask, render_template, request, jsonify, session
from flask_cors import CORS
from werkzeug.utils import secure_filename

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import warnings
warnings.filterwarnings('ignore')

# Add src to path for imports
sys.path.insert(0, os.path.join(os.path.dirname(__file__), 'src'))

# Import custom modules
from src.data_loader import DataLoader
from src.data_cleaner import DataCleaner
from src.feature_engineer import FeatureEngineer
from src.model_trainer import ModelTrainer
from src.model_evaluator import ModelEvaluator
from src.model_explainer import ModelExplainer
from src.model_comparison import ModelComparison
from src.visualization import Visualizer
from src.utils import ModelUtils

# Initialize Flask app
app = Flask(__name__, template_folder='webapp/templates', static_folder='webapp/static')
app.secret_key = 'your-secret-key-change-in-production'
CORS(app)

# Configurations
UPLOAD_FOLDER = Path('webapp/static/uploads')
OUTPUT_FOLDER = Path('webapp/static/outputs')
MODELS_FOLDER = Path('models')
ALLOWED_EXTENSIONS = {'csv', 'xlsx', 'xls'}

UPLOAD_FOLDER.mkdir(parents=True, exist_ok=True)
OUTPUT_FOLDER.mkdir(parents=True, exist_ok=True)
MODELS_FOLDER.mkdir(parents=True, exist_ok=True)

app.config['UPLOAD_FOLDER'] = str(UPLOAD_FOLDER)
app.config['MAX_CONTENT_LENGTH'] = 50 * 1024 * 1024  # 50MB max

# In-memory session storage (replace with Redis for production)
user_sessions = {}

# ============== Utilities ==============

def allowed_file(filename):
    """Check if file extension is allowed."""
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def get_session_id():
    """Get or create a session ID."""
    if 'session_id' not in session:
        session['session_id'] = str(uuid.uuid4())
    return session['session_id']

def get_user_data(session_id):
    """Get user data from session storage."""
    if session_id not in user_sessions:
        user_sessions[session_id] = {
            'data': None,
            'cleaned_data': None,
            'engineered_data': None,
            'X_train': None,
            'X_test': None,
            'y_train': None,
            'y_test': None,
            'scaler': None,
            'feature_names': None,
            'trained_models': {},
            'trainer': None,
            'evaluator': None,
            'evaluation_cache': {},
            'target_column': None,
            'task_type': None,
            'filepath': None,
        }
    return user_sessions[session_id]

def json_safe(value):
    """Convert numpy/pandas values into JSON-safe Python objects."""
    if isinstance(value, dict):
        return {str(k): json_safe(v) for k, v in value.items()}
    if isinstance(value, list):
        return [json_safe(v) for v in value]
    if isinstance(value, tuple):
        return [json_safe(v) for v in value]
    if isinstance(value, pd.DataFrame):
        return json_safe(value.to_dict(orient='records'))
    if isinstance(value, pd.Series):
        return json_safe(value.to_dict())
    if isinstance(value, np.ndarray):
        return json_safe(value.tolist())
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        if np.isnan(value) or np.isinf(value):
            return None
        return float(value)
    if pd.isna(value) if not isinstance(value, (list, dict, tuple, np.ndarray)) else False:
        return None
    return value

def dataframe_info(df):
    """Build the common dataset metadata payload used by the frontend."""
    return {
        'shape': list(df.shape),
        'columns': df.columns.tolist(),
        'dtypes': {col: str(dtype) for col, dtype in df.dtypes.items()},
        'missing': json_safe(df.isna().sum().to_dict()),
        'numeric_columns': df.select_dtypes(include=[np.number]).columns.tolist(),
        'categorical_columns': df.select_dtypes(include=['object', 'category']).columns.tolist(),
        'preview': json_safe(df.head(10).to_dict(orient='records')),
    }

def plot_path(prefix):
    filename = f"{prefix}_{uuid.uuid4().hex[:10]}.png"
    return OUTPUT_FOLDER / filename

def plot_url(path):
    return f"/static/outputs/{Path(path).name}"

# ============== ROUTES ==============

@app.route('/')
def index():
    """Render the main application page."""
    return render_template('index.html')

# -------- File Upload --------

@app.route('/api/upload', methods=['POST'])
def upload_file():
    """Handle file upload and return dataset info."""
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        
        if 'file' not in request.files:
            return jsonify({'error': 'No file provided'}), 400
        
        file = request.files['file']
        if file.filename == '':
            return jsonify({'error': 'No file selected'}), 400
        
        if not allowed_file(file.filename):
            return jsonify({'error': 'File type not allowed. Use CSV or Excel files.'}), 400
        
        filename = secure_filename(f"{session_id}_{file.filename}")
        filepath = UPLOAD_FOLDER / filename
        file.save(str(filepath))

        # Check empty file
        if filepath.stat().st_size == 0:
            return jsonify({'error': 'Uploaded file is empty'}), 400
        
        # Load data
        loader = DataLoader()
        try:
            if filepath.suffix.lower() == '.csv':
                df = loader.load_csv(str(filepath))
            else:
                df = loader.load_excel(str(filepath))
        except Exception as e:
            return jsonify({'error': f'Failed to read file: {str(e)}'}), 400
        
        # Store in session
        user_data['data'] = df
        user_data['filepath'] = str(filepath)
        
        # Safe summary
        try:
            summary = loader.get_summary().to_dict(orient='records')
        except Exception:
            summary = []
        
        info = dataframe_info(df)
        info.update({'filename': file.filename, 'summary': json_safe(summary)})
        
        return jsonify({
            'success': True,
            'message': f'File uploaded successfully: {df.shape[0]} rows, {df.shape[1]} columns',
            'data': json_safe(info)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------- Data Info --------

@app.route('/api/data/info', methods=['GET'])
def get_data_info():
    """Return dataset info."""
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        df = user_data['data']
        if df is None:
            return jsonify({'error': 'No data loaded. Upload a file first.'}), 400
        
        return jsonify({'success': True, 'data': dataframe_info(df)})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------- Data Statistics --------

@app.route('/api/data/statistics', methods=['GET'])
def get_statistics():
    """Return numeric and categorical statistics."""
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        df = user_data['data']
        if df is None:
            return jsonify({'error': 'No data loaded'}), 400
        
        numeric_stats = df.describe().to_dict()
        cat_cols = df.select_dtypes(include=['object', 'category']).columns
        cat_stats = {}
        for col in cat_cols:
            value_counts = df[col].value_counts().head(10).to_dict()
            cat_stats[col] = {'unique': int(df[col].nunique()), 'top_values': json_safe(value_counts)}
        
        return jsonify({
            'success': True,
            'numeric_statistics': json_safe(numeric_stats),
            'categorical_statistics': json_safe(cat_stats)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------- Data Cleaning --------

@app.route('/api/clean', methods=['POST'])
def clean_data():
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        df = user_data['data']
        if df is None:
            return jsonify({'error': 'No data loaded'}), 400
        
        options = request.json or {}
        cleaner = DataCleaner(df.copy())
        
        if options.get('clean_column_names'): cleaner.clean_column_names()
        if options.get('handle_missing'):
            cleaner.handle_missing_values(
                strategy=options.get('missing_strategy', 'median'),
                columns=options.get('missing_columns')
            )
        if options.get('handle_outliers'):
            cleaner.handle_outliers(
                method=options.get('outlier_method', 'iqr'),
                action=options.get('outlier_action', 'clip'),
                columns=options.get('outlier_columns')
            )
        if options.get('remove_duplicates'): cleaner.remove_duplicates()
        
        cleaned_df = cleaner.get_cleaned_data()
        user_data['data'] = cleaned_df
        user_data['cleaned_data'] = cleaned_df
        report = cleaner.get_cleaning_report().to_dict(orient='records')
        
        return jsonify({
            'success': True,
            'message': f'Data cleaned: {cleaned_df.shape[0]} rows, {cleaned_df.shape[1]} columns',
            'shape': list(cleaned_df.shape),
            'missing_after': cleaned_df.isna().sum().sum(),
            'report': json_safe(report),
            'preview': json_safe(cleaned_df.head(10).to_dict(orient='records')),
            'data_info': dataframe_info(cleaned_df)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------- Feature Engineering --------

@app.route('/api/features/engineer', methods=['POST'])
def engineer_features():
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        df = user_data['data']
        if df is None:
            return jsonify({'error': 'No data loaded'}), 400
        
        options = request.json or {}
        fe = FeatureEngineer(df.copy())
        
        if options.get('log_transform'): fe.add_log_transform(options['log_transform'])
        if options.get('sqrt_transform'): fe.add_sqrt_transform(options['sqrt_transform'])
        if options.get('binning'):
            for bin_config in options['binning']:
                fe.add_binned_feature(column=bin_config['column'], bins=bin_config.get('bins', 5))
        if options.get('age_column'): fe.add_age_group(options['age_column'])
        if options.get('encode_categorical'):
            fe.encode_categorical(columns=options['encode_categorical'], method=options.get('encoding_method', 'onehot'))
        
        transformed_df = fe.get_transformed_data()
        user_data['data'] = transformed_df
        user_data['engineered_data'] = transformed_df
        report = fe.get_feature_report().to_dict(orient='records')
        
        return jsonify({
            'success': True,
            'message': f'Features engineered: {transformed_df.shape[1]} features',
            'shape': list(transformed_df.shape),
            'columns': transformed_df.columns.tolist(),
            'report': json_safe(report),
            'preview': json_safe(transformed_df.head(10).to_dict(orient='records')),
            'data_info': dataframe_info(transformed_df)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------- Prepare for Modeling --------

@app.route('/api/prepare', methods=['POST'])
def prepare_for_modeling():
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        df = user_data['data']
        if df is None:
            return jsonify({'error': 'No data loaded'}), 400
        
        options = request.json or {}
        target_column = options.get('target_column')
        if not target_column or target_column not in df.columns:
            return jsonify({'error': 'Target column is required and must exist in data'}), 400
        
        # Determine task type
        task_type = options.get('task_type', 'auto')
        if task_type == 'auto':
            if df[target_column].nunique() <= 10 or df[target_column].dtype == 'object':
                task_type = 'classification'
            else:
                task_type = 'regression'
        
        fe = FeatureEngineer(df.copy())
        cat_cols = [c for c in df.select_dtypes(include=['object', 'category']).columns if c != target_column]
        if cat_cols: fe.encode_categorical(columns=cat_cols, method='onehot')
        
        X_train, X_test, y_train, y_test = fe.prepare_for_modeling(
            target_column=target_column,
            test_size=options.get('test_size', 0.2),
            stratify=(task_type == 'classification'),
            scale=options.get('scale', True),
            scale_method=options.get('scale_method', 'standard')
        )
        
        user_data.update({
            'X_train': X_train, 'X_test': X_test, 'y_train': y_train, 'y_test': y_test,
            'scaler': fe.scaler, 'feature_names': X_train.columns.tolist(),
            'target_column': target_column, 'task_type': task_type
        })
        
        target_info = y_train.value_counts().to_dict() if task_type == 'classification' else {
            'mean': float(y_train.mean()),
            'std': float(y_train.std()),
            'min': float(y_train.min()),
            'max': float(y_train.max())
        }
        
        return jsonify({
            'success': True,
            'message': 'Data prepared for modeling',
            'task_type': task_type,
            'train_shape': list(X_train.shape),
            'test_shape': list(X_test.shape),
            'features': X_train.columns.tolist(),
            'target_distribution': json_safe(target_info)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------- Train, Evaluate, Explain, Visualize, Save, Predict --------

@app.route('/api/visualize', methods=['POST'])
def visualize():
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        df = user_data['data']
        options = request.json or {}
        plot_type = options.get('plot_type')
        if df is None and plot_type not in {'confusion_matrix', 'roc_curve'}:
            return jsonify({'error': 'No data loaded'}), 400

        save_path = plot_path(plot_type or 'plot')
        viz = Visualizer(style='whitegrid', figsize=(9, 5), palette='mako', dpi=130)

        if plot_type == 'distributions_grid':
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if not numeric_cols:
                return jsonify({'error': 'No numeric columns available to visualize'}), 400
            viz.plot_distributions_grid(df, columns=numeric_cols[:12], save_path=str(save_path))
        elif plot_type == 'correlation':
            numeric_cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if len(numeric_cols) < 2:
                return jsonify({'error': 'At least two numeric columns are required'}), 400
            viz.plot_correlation_heatmap(df, columns=numeric_cols, save_path=str(save_path))
        elif plot_type == 'distribution':
            column = options.get('column')
            if column not in df.columns:
                return jsonify({'error': 'Select a valid column'}), 400
            viz.plot_distribution(df, column, save_path=str(save_path))
        elif plot_type == 'scatter':
            x, y = options.get('x'), options.get('y')
            if x not in df.columns or y not in df.columns:
                return jsonify({'error': 'Select valid X and Y columns'}), 400
            viz.plot_scatter(df, x, y, save_path=str(save_path))
        elif plot_type == 'boxplot':
            column = options.get('column')
            if column not in df.columns:
                return jsonify({'error': 'Select a valid column'}), 400
            viz.plot_boxplot(df, column, save_path=str(save_path))
        elif plot_type == 'countplot':
            column = options.get('column')
            if column not in df.columns:
                return jsonify({'error': 'Select a valid column'}), 400
            viz.plot_countplot(df, column, save_path=str(save_path))
        elif plot_type == 'confusion_matrix':
            cache = user_data.get('evaluation_cache', {}).get(options.get('model'))
            if not cache:
                return jsonify({'error': 'Evaluate this model before plotting'}), 400
            viz.plot_confusion_matrix(cache['y_true'], cache['y_pred'], save_path=str(save_path))
        elif plot_type == 'roc_curve':
            cache = user_data.get('evaluation_cache', {}).get(options.get('model'))
            if not cache or cache.get('y_proba') is None:
                return jsonify({'error': 'This model does not have ROC probability data'}), 400
            y_true = np.asarray(cache['y_true'])
            if len(np.unique(y_true)) != 2:
                return jsonify({'error': 'ROC curve is available for binary classification only'}), 400
            viz.plot_roc_curve(y_true, np.asarray(cache['y_proba']), save_path=str(save_path))
        else:
            return jsonify({'error': f"Unsupported plot type: {plot_type}"}), 400

        plt.close('all')
        return jsonify({'success': True, 'plot_url': plot_url(save_path)})
    except Exception as e:
        plt.close('all')
        return jsonify({'error': str(e)}), 500

@app.route('/api/train', methods=['POST'])
def train_models():
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        X_train, y_train = user_data['X_train'], user_data['y_train']
        task_type = user_data['task_type']
        if X_train is None or y_train is None or task_type is None:
            return jsonify({'error': 'Prepare data before training models'}), 400

        requested = (request.json or {}).get('models') or []
        trainer = ModelTrainer(task_type=task_type)
        available = set(trainer.get_available_models())
        results = []

        if task_type == 'classification':
            class_counts = pd.Series(y_train).value_counts()
            cv_folds = int(max(2, min(5, class_counts.min()))) if class_counts.min() >= 2 else 2
        else:
            cv_folds = int(max(2, min(5, len(y_train))))

        for model_name in requested:
            if model_name not in available:
                results.append({'model': model_name, 'status': 'failed', 'error': 'Model is not available'})
                continue
            try:
                trainer.train_model(model_name, X_train, y_train, cv_folds=cv_folds)
                summary = trainer.get_training_summary()
                row = summary[summary['model'] == model_name].iloc[-1].to_dict()
                results.append({
                    'model': model_name,
                    'status': 'success',
                    'cv_score': float(row['cv_score']),
                    'cv_std': float(row['cv_std'])
                })
            except Exception as e:
                results.append({'model': model_name, 'status': 'failed', 'error': str(e)})

        user_data['trainer'] = trainer
        user_data['trained_models'] = trainer.models
        trained_count = len(trainer.models)
        if trained_count == 0:
            return jsonify({'error': 'No models trained successfully', 'results': results}), 400

        return jsonify({
            'success': True,
            'message': f'Trained {trained_count} model(s) successfully',
            'results': json_safe(results)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/evaluate', methods=['POST'])
def evaluate_models():
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        trainer = user_data.get('trainer')
        X_test, y_test = user_data['X_test'], user_data['y_test']
        task_type = user_data['task_type']
        if trainer is None or X_test is None or y_test is None:
            return jsonify({'error': 'Train models before evaluation'}), 400

        evaluator = ModelEvaluator(task_type=task_type)
        model_names = (request.json or {}).get('models') or list(trainer.models.keys())
        cache = {}

        for model_name in model_names:
            if model_name not in trainer.models:
                continue
            y_pred = trainer.predict(X_test, model_name=model_name)
            y_proba = None
            if task_type == 'classification':
                try:
                    y_proba = trainer.predict_proba(X_test, model_name=model_name)
                except Exception:
                    y_proba = None
            evaluator.evaluate(y_test, y_pred, y_proba=y_proba, model_name=model_name)
            cache[model_name] = {'y_true': np.asarray(y_test), 'y_pred': np.asarray(y_pred), 'y_proba': y_proba}

        comparison = evaluator.compare_models()
        user_data['evaluator'] = evaluator
        user_data['evaluation_cache'] = cache

        return jsonify({
            'success': True,
            'task_type': task_type,
            'comparison': json_safe(comparison)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/explain', methods=['POST'])
def explain_model():
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        trainer = user_data.get('trainer')
        X_train, X_test = user_data['X_train'], user_data['X_test']
        model_name = (request.json or {}).get('model')
        if trainer is None or model_name not in trainer.models:
            return jsonify({'error': 'Select a trained model first'}), 400

        save_path = plot_path(f'explain_{model_name}')
        feature_importance = None
        try:
            explainer = ModelExplainer(
                trainer.get_model(model_name),
                X_background=X_train,
                feature_names=user_data.get('feature_names')
            )
            explainer.calculate_shap_values(X_test.head(min(50, len(X_test))))
            feature_importance = explainer.get_feature_importance()
            explainer.plot_summary(plot_type='bar', max_display=20, save_path=str(save_path))
        except Exception:
            importance = trainer.get_feature_importance(model_name)
            if importance is None:
                return jsonify({'error': 'This model does not expose explainable feature importances'}), 400
            feature_importance = importance.rename(columns={'importance': 'mean_abs_shap'})
            viz = Visualizer(style='whitegrid', figsize=(9, 6), palette='mako', dpi=130)
            viz.plot_feature_importance(importance, save_path=str(save_path))

        plt.close('all')
        return jsonify({
            'success': True,
            'plot_url': plot_url(save_path),
            'feature_importance': json_safe(feature_importance.head(30))
        })
    except Exception as e:
        plt.close('all')
        return jsonify({'error': str(e)}), 500

@app.route('/api/predict', methods=['POST'])
def predict():
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        trainer = user_data.get('trainer')
        payload = request.json or {}
        model_name = payload.get('model')
        if trainer is None or model_name not in trainer.models:
            return jsonify({'error': 'Select a trained model first'}), 400

        feature_names = user_data.get('feature_names') or []
        input_data = payload.get('data') or {}
        row = {feature: float(input_data.get(feature, 0) or 0) for feature in feature_names}
        X = pd.DataFrame([row], columns=feature_names)

        predictions = trainer.predict(X, model_name=model_name)
        probabilities = None
        if user_data.get('task_type') == 'classification':
            try:
                probabilities = trainer.predict_proba(X, model_name=model_name)
            except Exception:
                probabilities = None

        return jsonify({
            'success': True,
            'predictions': json_safe(predictions),
            'probabilities': json_safe(probabilities)
        })
    except Exception as e:
        return jsonify({'error': str(e)}), 500

@app.route('/api/save_model', methods=['POST'])
def save_model():
    try:
        session_id = get_session_id()
        user_data = get_user_data(session_id)
        trainer = user_data.get('trainer')
        payload = request.json or {}
        model_name = payload.get('model')
        save_name = secure_filename(payload.get('save_name') or model_name or 'model')
        if trainer is None or model_name not in trainer.models:
            return jsonify({'error': 'Select a trained model first'}), 400

        utils = ModelUtils(models_dir=str(MODELS_FOLDER))
        saved_path = utils.save_model(
            trainer.get_model(model_name),
            save_name,
            scaler=user_data.get('scaler'),
            feature_names=user_data.get('feature_names'),
            metadata={
                'source_model': model_name,
                'task_type': user_data.get('task_type'),
                'target_column': user_data.get('target_column')
            }
        )
        return jsonify({'success': True, 'message': f'Model saved to {saved_path}', 'path': saved_path})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------- Session Reset --------

@app.route('/api/reset', methods=['POST'])
def reset_session():
    try:
        session_id = get_session_id()
        if session_id in user_sessions: del user_sessions[session_id]
        return jsonify({'success': True, 'message': 'Session reset successfully'})
    except Exception as e:
        return jsonify({'error': str(e)}), 500

# -------- Error handlers --------

@app.errorhandler(404)
def not_found(e): return jsonify({'error': 'Endpoint not found'}), 404
@app.errorhandler(500)
def server_error(e): return jsonify({'error': 'Internal server error'}), 500

# -------- Run App --------

if __name__ == '__main__':
    port = int(os.environ.get('PORT', 3300))
    print("\n" + "="*60)
    print("🔬 Data Science Web Application")
    print("="*60)
    print(f"Starting server at http://localhost:{port}")
    print("="*60 + "\n")
    app.run(debug=True, host='0.0.0.0', port=port)
