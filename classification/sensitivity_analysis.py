import os
import pickle
import warnings
from datetime import datetime

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix
)

# Suppress warnings
warnings.filterwarnings('ignore')

# Attempt to import required libraries
try:
    from xgbordinal import XGBOrdinal
except ImportError:
    print("ERROR: 'xgbordinal' package not found.")
    print("Please install it using: pip install xgbordinal")
    exit()

try:
    import xgboost as xgb
except ImportError:
    print("ERROR: 'xgboost' package not found.")
    print("Please install it using: pip install xgboost")
    exit()

try:
    import lightgbm as lgb
except ImportError:
    print("ERROR: 'lightgbm' package not found.")
    print("Please install it using: pip install lightgbm")
    exit()

try:
    from catboost import CatBoostClassifier
except ImportError:
    print("ERROR: 'catboost' package not found.")
    print("Please install it using: pip install catboost")
    exit()

# ============================================================================
# CONFIGURATION
# ============================================================================

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
PROJECT_ROOT = os.path.dirname(SCRIPT_DIR)

# Directories
RESULTS_DIR = os.path.join(PROJECT_ROOT, 'results', 'sensitivity_analysis')
VISUALIZATIONS_DIR = os.path.join(RESULTS_DIR, 'visualizations')
MODELS_DIR = os.path.join(PROJECT_ROOT, 'models')
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(VISUALIZATIONS_DIR, exist_ok=True)

# File Paths
DATASET_PATH = os.path.join(PROJECT_ROOT, 'dataset', 'dataset_selective_classes.csv')
FEATURE_SUBSET_PATH = os.path.join(MODELS_DIR, 'feature_selection', 'best_feature_subset.pkl')
TUNED_ORDINAL_PATH = os.path.join(MODELS_DIR, 'hyperparameter_tuning', 'tuned_xgbordinal.pkl')

# Data Configuration
TARGET_COLUMN = 'Carcinogenicity'
EXCLUDE_COLUMNS = ['CID']
VALID_CLASSES = ['Group 1', 'Group 2', 'Group 3']
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15

# Ordinal Mapping (Must match previous scripts)
ORDINAL_MAPPING = {
    'Group 3': 0,
    'Group 2': 1,
    'Group 1': 2
}
INV_ORDINAL_MAPPING = {v: k for k, v in ORDINAL_MAPPING.items()}

# Evaluation Criteria
CRITERIA = ['Accuracy', 'Precision', 'Recall', 'F1-Score']

# Cross Validation Configuration
N_FOLDS = 5
CV_RANDOM_STATE = 43

# 8 Pre-defined Weight Distributions for Sensitivity Analysis
WEIGHT_TRIALS = [
    {'name': 'Trial 1: Equal Weights', 'weights': [0.25, 0.25, 0.25, 0.25]},
    {'name': 'Trial 2: Accuracy-Focused', 'weights': [0.40, 0.20, 0.20, 0.20]},
    {'name': 'Trial 3: Precision-Focused', 'weights': [0.20, 0.40, 0.20, 0.20]},
    {'name': 'Trial 4: Recall-Focused', 'weights': [0.20, 0.20, 0.40, 0.20]},
    {'name': 'Trial 5: F1-Score-Focused', 'weights': [0.20, 0.20, 0.20, 0.40]},
    {'name': 'Trial 6: Balanced Emphasis (A+P)', 'weights': [0.30, 0.30, 0.20, 0.20]},
    {'name': 'Trial 7: Conservative (R+F1)', 'weights': [0.20, 0.20, 0.30, 0.30]},
    {'name': 'Trial 8: Aggressive (A+R)', 'weights': [0.30, 0.20, 0.30, 0.20]},
]


# ============================================================================
# DATA LOADING AND PREPROCESSING
# ============================================================================

def load_and_preprocess_data():
    """
    Load dataset, apply feature selection, and prepare full dataset for CV.
    Returns X, y variants, global sample weights, and preprocessing objects.
    """
    print(f"Loading data from {DATASET_PATH}...")

    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    print(f"Initial dataset shape: {df.shape}")

    # Remove rows with 'No data'
    df = df[df[TARGET_COLUMN] != 'No data'].copy()

    # Filter classes
    df = df[df[TARGET_COLUMN].isin(VALID_CLASSES)].copy()
    print(f"Dataset shape after filtering classes: {df.shape}")

    if df.shape[0] == 0:
        raise ValueError("No data remaining after filtering.")

    # Define features and target
    X = df.drop(columns=EXCLUDE_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Preprocess features (Clip)
    X.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE, inplace=True)

    # Apply feature selection
    print("Applying feature selection...")
    if not os.path.exists(FEATURE_SUBSET_PATH):
        raise FileNotFoundError(f"Feature subset file not found at {FEATURE_SUBSET_PATH}")

    with open(FEATURE_SUBSET_PATH, 'rb') as f:
        subset_data = pickle.load(f)

    selected_features = subset_data.get('selected_features')
    if not selected_features:
        raise ValueError("No selected features found in the .pkl file.")

    # Filter columns
    missing_cols = [f for f in selected_features if f not in X.columns]
    if missing_cols:
        raise ValueError(f"The dataset is missing features required by the selection: {missing_cols}")

    X = X[selected_features]
    print(f"Features reduced to: {X.shape[1]}")

    # Encode target (LabelEncoder for classifiers that prefer standard encoding)
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Map to ordinal (For XGBOrdinal)
    y_ordinal = y.map(ORDINAL_MAPPING)

    # Compute GLOBAL sample weights (used for CV splits)
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_ordinal)

    print(f"Full dataset prepared for {N_FOLDS}-Fold CV.")

    return {
        'X': X,
        'y_ordinal': y_ordinal,
        'y_encoded': y_encoded,
        'sample_weights': sample_weights,
        'label_encoder': label_encoder,
        'selected_features': selected_features
    }


# ============================================================================
# MODEL TRAINING
# ============================================================================

def train_xgbordinal(X_train, y_train_ordinal, sample_weights_train, best_params):
    """Train XGBOrdinal model on a specific fold."""
    model = XGBOrdinal(
        **best_params,
        random_state=42,
        n_jobs=-1
    )

    model.fit(
        X_train,
        y_train_ordinal,
        sample_weight=sample_weights_train
    )
    return model


def train_lightgbm(X_train, y_train_enc, sample_weights_train):
    """Train LightGBM model on a specific fold."""
    num_classes = len(VALID_CLASSES)

    model = lgb.LGBMClassifier(
        objective='multiclass',
        num_class=num_classes,
        metric='multi_logloss',
        random_state=42,
        verbose=-1
    )

    model.fit(
        X_train,
        y_train_enc,
        sample_weight=sample_weights_train
    )
    return model


def train_catboost(X_train, y_train_enc, sample_weights_train):
    """Train CatBoost model on a specific fold."""
    num_classes = len(VALID_CLASSES)

    model = CatBoostClassifier(
        loss_function='MultiClass',
        classes_count=num_classes,
        eval_metric='Accuracy',
        random_state=42,
        verbose=False
    )

    model.fit(
        X_train,
        y_train_enc,
        sample_weight=sample_weights_train
    )
    return model


# ============================================================================
# MODEL EVALUATION
# ============================================================================

def evaluate_model_fold(model, model_name, X_test, y_test_enc, label_encoder, is_ordinal=False):
    """Evaluate a trained model on a specific fold and return metrics."""

    # Make predictions
    if is_ordinal:
        y_pred_ordinal = model.predict(X_test)
        # Convert ordinal predictions back to label encoder encoding
        # Handle potential output shape from XGBOrdinal
        y_pred_ordinal = np.array(y_pred_ordinal).flatten()

        y_pred_labels = pd.Series(y_pred_ordinal).map(INV_ORDINAL_MAPPING)
        # Handle cases where mapping might fail if prediction is out of bounds (unlikely but safe)
        y_pred_labels = y_pred_labels.fillna('Group 2')

        y_pred = label_encoder.transform(y_pred_labels)
    else:
        y_pred = model.predict(X_test)

    # Flatten if necessary
    if isinstance(y_pred, np.ndarray) and len(y_pred.shape) > 1:
        y_pred = y_pred.flatten()

    # Calculate metrics
    accuracy = accuracy_score(y_test_enc, y_pred)
    precision = precision_score(y_test_enc, y_pred, average='weighted', zero_division=0)
    recall = recall_score(y_test_enc, y_pred, average='weighted', zero_division=0)
    f1 = f1_score(y_test_enc, y_pred, average='weighted', zero_division=0)

    return {
        'Accuracy': accuracy,
        'Precision': precision,
        'Recall': recall,
        'F1-Score': f1
    }


# ============================================================================
# CROSS VALIDATION RUNNER
# ============================================================================

def run_cross_validation(data, best_params):
    """
    Runs 5-fold stratified cross validation for all models.
    Returns averaged metrics for each model.
    """
    print("\n" + "=" * 60)
    print(f"RUNNING {N_FOLDS}-FOLD STRATIFIED CROSS VALIDATION")
    print("=" * 60)

    X = data['X']
    y_ordinal = data['y_ordinal']
    y_encoded = data['y_encoded']
    sample_weights = data['sample_weights']
    label_encoder = data['label_encoder']

    skf = StratifiedKFold(n_splits=N_FOLDS, shuffle=True, random_state=CV_RANDOM_STATE)

    # Storage for metrics per fold
    model_fold_metrics = {
        'XGBOrdinal': [],
        'LightGBM': [],
        'CatBoost': []
    }

    fold_idx = 1
    for train_index, test_index in skf.split(X, y_encoded):
        print(f"\n--- Processing Fold {fold_idx}/{N_FOLDS} ---")

        # Split data
        X_train, X_test = X.iloc[train_index], X.iloc[test_index]
        y_train_enc, y_test_enc = y_encoded[train_index], y_encoded[test_index]
        y_train_ordinal = y_ordinal.iloc[train_index]

        # Subset global sample weights for the training fold
        sample_weights_train = sample_weights[train_index]

        # Prepare fold data dictionary for training functions
        fold_data = {
            'X_train': X_train,
            'X_test': X_test,
            'y_train_enc': y_train_enc,
            'y_test_enc': y_test_enc,
            'y_train_ordinal': y_train_ordinal,
            'sample_weights_train': sample_weights_train,
            'label_encoder': label_encoder
        }

        # --- Train and Evaluate XGBOrdinal ---
        print(f"  Training XGBOrdinal (Fold {fold_idx})...")
        xgb_model = train_xgbordinal(
            fold_data['X_train'], fold_data['y_train_ordinal'], fold_data['sample_weights_train'], best_params
        )
        metrics_xgb = evaluate_model_fold(
            xgb_model, 'XGBOrdinal', fold_data['X_test'], fold_data['y_test_enc'],
            fold_data['label_encoder'], is_ordinal=True
        )
        model_fold_metrics['XGBOrdinal'].append(metrics_xgb)

        # --- Train and Evaluate LightGBM ---
        print(f"  Training LightGBM (Fold {fold_idx})...")
        lgb_model = train_lightgbm(
            fold_data['X_train'], fold_data['y_train_enc'], fold_data['sample_weights_train']
        )
        metrics_lgb = evaluate_model_fold(
            lgb_model, 'LightGBM', fold_data['X_test'], fold_data['y_test_enc'],
            fold_data['label_encoder'], is_ordinal=False
        )
        model_fold_metrics['LightGBM'].append(metrics_lgb)

        # --- Train and Evaluate CatBoost ---
        print(f"  Training CatBoost (Fold {fold_idx})...")
        cat_model = train_catboost(
            fold_data['X_train'], fold_data['y_train_enc'], fold_data['sample_weights_train']
        )
        metrics_cat = evaluate_model_fold(
            cat_model, 'CatBoost', fold_data['X_test'], fold_data['y_test_enc'],
            fold_data['label_encoder'], is_ordinal=False
        )
        model_fold_metrics['CatBoost'].append(metrics_cat)

        fold_idx += 1

    # Average metrics across folds
    print("\n" + "=" * 60)
    print("CALCULATING CV-AVERAGED METRICS")
    print("=" * 60)

    averaged_metrics = {}

    for model_name, folds_list in model_fold_metrics.items():
        avg_acc = np.mean([m['Accuracy'] for m in folds_list])
        avg_prec = np.mean([m['Precision'] for m in folds_list])
        avg_rec = np.mean([m['Recall'] for m in folds_list])
        avg_f1 = np.mean([m['F1-Score'] for m in folds_list])

        averaged_metrics[model_name] = {
            'Accuracy': avg_acc,
            'Precision': avg_prec,
            'Recall': avg_rec,
            'F1-Score': avg_f1
        }

        print(f"\n{model_name} CV-Averaged Results:")
        print(f"Accuracy: {avg_acc:.4f}")
        print(f"Precision (Weighted): {avg_prec:.4f}")
        print(f"Recall (Weighted): {avg_rec:.4f}")
        print(f"F1-Score (Weighted): {avg_f1:.4f}")

    return averaged_metrics


# ============================================================================
# SENSITIVITY ANALYSIS
# ============================================================================

def calculate_sensitivity_metrics(metrics, weights):
    """
    Calculate CS (Criterion Score), CW (Criterion Weight), and WCS (Weighted Criterion Score).
    """
    results = {}
    total_weighted_score = 0.0

    for i, criterion in enumerate(CRITERIA):
        cs = metrics[criterion]  # Criterion Score
        cw = weights[i]  # Criterion Weight
        wcs = cs * cw  # Weighted Criterion Score

        results[criterion] = {
            'CS': cs,
            'CW': cw,
            'WCS': wcs
        }
        total_weighted_score += wcs

    results['Total_Weighted_Score'] = total_weighted_score
    return results


def run_sensitivity_analysis(models_results):
    """
    Run sensitivity analysis across all 8 weight distribution trials.
    """
    print("\n" + "=" * 60)
    print("SENSITIVITY ANALYSIS")
    print("=" * 60)

    sensitivity_results = {
        'models': list(models_results.keys()),
        'criteria': CRITERIA,
        'trials': [],
        'model_summary': {}
    }

    # Process each trial
    for trial in WEIGHT_TRIALS:
        trial_name = trial['name']
        weights = trial['weights']

        print(f"\n{trial_name}: {weights}")

        trial_data = {
            'name': trial_name,
            'weights': weights,
            'model_results': {}
        }

        # Calculate sensitivity metrics for each model
        for model_name, metrics in models_results.items():
            model_sensitivity = calculate_sensitivity_metrics(metrics, weights)
            trial_data['model_results'][model_name] = model_sensitivity

        sensitivity_results['trials'].append(trial_data)

    # Calculate model summary (average WCS across all trials)
    print("\n" + "=" * 60)
    print("MODEL SUMMARY (Average WCS Across All Trials)")
    print("=" * 60)

    for model_name in models_results.keys():
        total_wcs_by_criterion = {criterion: 0.0 for criterion in CRITERIA}
        total_tws = 0.0

        for trial in sensitivity_results['trials']:
            for criterion in CRITERIA:
                total_wcs_by_criterion[criterion] += trial['model_results'][model_name][criterion]['WCS']
            total_tws += trial['model_results'][model_name]['Total_Weighted_Score']

        # Average across 8 trials
        avg_wcs_by_criterion = {
            criterion: total_wcs_by_criterion[criterion] / 8
            for criterion in CRITERIA
        }
        avg_tws = total_tws / 8

        sensitivity_results['model_summary'][model_name] = {
            'avg_wcs_by_criterion': avg_wcs_by_criterion,
            'avg_total_weighted_score': avg_tws
        }

        print(f"\n{model_name}:")
        print(f"  Average Total Weighted Score: {avg_tws:.4f}")
        for criterion in CRITERIA:
            print(f"  - {criterion} WCS: {avg_wcs_by_criterion[criterion]:.4f}")

    return sensitivity_results


# ============================================================================
# DATA EXPORT
# ============================================================================

def export_results(sensitivity_results, models_results):
    """Export results to CSV files."""
    print("\n" + "=" * 60)
    print("EXPORTING RESULTS")
    print("=" * 60)

    # Export trial results
    trial_rows = []
    for trial in sensitivity_results['trials']:
        for model_name in sensitivity_results['models']:
            row = {
                'Trial': trial['name'],
                'Model': model_name,
                'Accuracy_Weight': trial['weights'][0],
                'Precision_Weight': trial['weights'][1],
                'Recall_Weight': trial['weights'][2],
                'F1_Score_Weight': trial['weights'][3],
                'Accuracy_CS': trial['model_results'][model_name]['Accuracy']['CS'],
                'Accuracy_CW': trial['model_results'][model_name]['Accuracy']['CW'],
                'Accuracy_WCS': trial['model_results'][model_name]['Accuracy']['WCS'],
                'Precision_CS': trial['model_results'][model_name]['Precision']['CS'],
                'Precision_CW': trial['model_results'][model_name]['Precision']['CW'],
                'Precision_WCS': trial['model_results'][model_name]['Precision']['WCS'],
                'Recall_CS': trial['model_results'][model_name]['Recall']['CS'],
                'Recall_CW': trial['model_results'][model_name]['Recall']['CW'],
                'Recall_WCS': trial['model_results'][model_name]['Recall']['WCS'],
                'F1_Score_CS': trial['model_results'][model_name]['F1-Score']['CS'],
                'F1_Score_CW': trial['model_results'][model_name]['F1-Score']['CW'],
                'F1_Score_WCS': trial['model_results'][model_name]['F1-Score']['WCS'],
                'Total_Weighted_Score': trial['model_results'][model_name]['Total_Weighted_Score']
            }
            trial_rows.append(row)

    trial_df = pd.DataFrame(trial_rows)
    trial_path = os.path.join(RESULTS_DIR, 'trial_results.csv')
    trial_df.to_csv(trial_path, index=False)
    print(f"Trial results saved to {trial_path}")

    # Export model comparison summary
    summary_rows = []
    for model_name in sensitivity_results['models']:
        summary = sensitivity_results['model_summary'][model_name]
        row = {
            'Model': model_name,
            'Accuracy': models_results[model_name]['Accuracy'],
            'Precision': models_results[model_name]['Precision'],
            'Recall': models_results[model_name]['Recall'],
            'F1_Score': models_results[model_name]['F1-Score'],
            'Avg_Accuracy_WCS': summary['avg_wcs_by_criterion']['Accuracy'],
            'Avg_Precision_WCS': summary['avg_wcs_by_criterion']['Precision'],
            'Avg_Recall_WCS': summary['avg_wcs_by_criterion']['Recall'],
            'Avg_F1_Score_WCS': summary['avg_wcs_by_criterion']['F1-Score'],
            'Avg_Total_Weighted_Score': summary['avg_total_weighted_score']
        }
        summary_rows.append(row)

    summary_df = pd.DataFrame(summary_rows)
    summary_path = os.path.join(RESULTS_DIR, 'model_comparison.csv')
    summary_df.to_csv(summary_path, index=False)
    print(f"Model comparison summary saved to {summary_path}")

    return trial_df, summary_df


# ============================================================================
# VISUALIZATION
# ============================================================================

def generate_visualizations(sensitivity_results, trial_df, summary_df):
    """Generate all visualizations for the sensitivity analysis."""
    print("\n" + "=" * 60)
    print("GENERATING VISUALIZATIONS")
    print("=" * 60)

    # Set style
    sns.set_style("whitegrid")
    plt.rcParams['figure.dpi'] = 100
    plt.rcParams['savefig.dpi'] = 100
    plt.rcParams['font.size'] = 10

    # 1. Bar Chart: Model Performance Comparison Across Trials
    print("\nGenerating bar chart...")
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    axes = axes.flatten()

    for idx, criterion in enumerate(CRITERIA):
        ax = axes[idx]
        x = np.arange(len(WEIGHT_TRIALS))  # 8 trials
        width = 0.25

        trial_names = [t['name'].split(':')[0].strip() for t in WEIGHT_TRIALS]

        for i, model_name in enumerate(sensitivity_results['models']):
            wcs_values = [
                t['model_results'][model_name][criterion]['WCS']
                for t in sensitivity_results['trials']
            ]
            ax.bar(
                x + i * width,
                wcs_values,
                width,
                label=model_name
            )

        ax.set_xlabel('Trial')
        ax.set_ylabel('WCS (Weighted Criterion Score)')
        ax.set_title(f'{criterion} - WCS Across Trials')
        ax.set_xticks(x + width * 1.5)
        ax.set_xticklabels(trial_names, rotation=45, ha='right')
        ax.legend(loc='best')
        ax.set_ylim(0, 0.3)  # Adjusted based on WCS values

    plt.tight_layout()
    bar_chart_path = os.path.join(VISUALIZATIONS_DIR, 'trial_comparison_bar.png')
    plt.savefig(bar_chart_path, bbox_inches='tight')
    plt.close()
    print(f"Bar chart saved to {bar_chart_path}")

    # 2. Radar Chart: Performance Profiles for Each Model
    print("\nGenerating radar chart...")
    fig, axes = plt.subplots(1, 3, figsize=(18, 6), subplot_kw={'projection': 'polar'})

    model_colors = {'XGBOrdinal': '#1f77b4', 'LightGBM': '#ff7f0e', 'CatBoost': '#2ca02c'}

    for idx, model_name in enumerate(sensitivity_results['models']):
        ax = axes[idx]
        angles = np.linspace(0, 2 * np.pi, len(CRITERIA), endpoint=False).tolist()
        angles += angles[:1]  # Close the loop

        # Get average WCS for each criterion
        values = [
            sensitivity_results['model_summary'][model_name]['avg_wcs_by_criterion'][criterion]
            for criterion in CRITERIA
        ]
        values += values[:1]  # Close the loop

        ax.plot(angles, values, 'o-', linewidth=2, color=model_colors[model_name],
                label=f'{model_name} (TWS: {sensitivity_results["model_summary"][model_name]["avg_total_weighted_score"]:.4f})')
        ax.fill(angles, values, alpha=0.15, color=model_colors[model_name])

        ax.set_theta_offset(np.pi / 2)
        ax.set_theta_direction(-1)
        ax.set_xticks(angles[:-1])
        ax.set_xticklabels(CRITERIA)
        ax.set_ylim(0, max(max(values), 0.3))
        ax.set_title(f'{model_name} Performance Profile', fontsize=12, pad=20)
        ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.0))

    plt.tight_layout()
    radar_chart_path = os.path.join(VISUALIZATIONS_DIR, 'model_radar_chart.png')
    plt.savefig(radar_chart_path, bbox_inches='tight')
    plt.close()
    print(f"Radar chart saved to {radar_chart_path}")

    # 3. Heatmap: WCS Values Across Models and Trials
    print("\nGenerating heatmap...")
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Heatmap 1: Total Weighted Score by Model and Trial
    tws_matrix = np.zeros((len(sensitivity_results['models']), len(WEIGHT_TRIALS)))
    for i, model_name in enumerate(sensitivity_results['models']):
        for j, trial in enumerate(sensitivity_results['trials']):
            tws_matrix[i, j] = trial['model_results'][model_name]['Total_Weighted_Score']

    sns.heatmap(
        tws_matrix,
        annot=True,
        fmt='.4f',
        cmap='YlOrRd',
        xticklabels=[t['name'].split(':')[0].strip() for t in WEIGHT_TRIALS],
        yticklabels=sensitivity_results['models'],
        ax=axes[0],
        cbar_kws={'label': 'Total Weighted Score'}
    )
    axes[0].set_title('Total Weighted Score by Model and Trial')
    axes[0].set_xlabel('Trial')
    axes[0].set_ylabel('Model')

    # Heatmap 2: Average WCS by Model and Criterion
    avg_wcs_matrix = np.zeros((len(sensitivity_results['models']), len(CRITERIA)))
    for i, model_name in enumerate(sensitivity_results['models']):
        for j, criterion in enumerate(CRITERIA):
            avg_wcs_matrix[i, j] = sensitivity_results['model_summary'][model_name]['avg_wcs_by_criterion'][criterion]

    sns.heatmap(
        avg_wcs_matrix,
        annot=True,
        fmt='.4f',
        cmap='Blues',
        xticklabels=CRITERIA,
        yticklabels=sensitivity_results['models'],
        ax=axes[1],
        cbar_kws={'label': 'Average WCS'}
    )
    axes[1].set_title('Average WCS by Model and Criterion')
    axes[1].set_xlabel('Criterion')
    axes[1].set_ylabel('Model')

    plt.tight_layout()
    heatmap_path = os.path.join(VISUALIZATIONS_DIR, 'wcs_heatmap.png')
    plt.savefig(heatmap_path, bbox_inches='tight')
    plt.close()
    print(f"Heatmap saved to {heatmap_path}")

    # 4. Bar Chart: Average WCS by Model and Criterion
    print("\nGenerating average WCS bar chart...")
    fig, ax = plt.subplots(figsize=(10, 6))

    x = np.arange(len(CRITERIA))
    width = 0.25

    for i, model_name in enumerate(sensitivity_results['models']):
        avg_wcs = [
            sensitivity_results['model_summary'][model_name]['avg_wcs_by_criterion'][criterion]
            for criterion in CRITERIA
        ]
        ax.bar(
            x + i * width,
            avg_wcs,
            width,
            label=model_name,
            color=model_colors[model_name]
        )

    ax.set_xlabel('Criterion')
    ax.set_ylabel('Average WCS')
    ax.set_title('Average WCS by Model and Criterion')
    ax.set_xticks(x + width * 1.5)
    ax.set_xticklabels(CRITERIA)
    ax.legend()
    ax.set_ylim(0, float(np.max(avg_wcs_matrix)) * 1.1)

    plt.tight_layout()
    avg_wcs_chart_path = os.path.join(VISUALIZATIONS_DIR, 'avg_wcs_bar_chart.png')
    plt.savefig(avg_wcs_chart_path, bbox_inches='tight')
    plt.close()
    print(f"Average WCS bar chart saved to {avg_wcs_chart_path}")

    # 5. Bar Chart: Total Weighted Score Comparison
    print("\nGenerating TWS comparison chart...")
    fig, ax = plt.subplots(figsize=(10, 6))

    models = sensitivity_results['models']
    avg_tws = [
        sensitivity_results['model_summary'][model_name]['avg_total_weighted_score']
        for model_name in models
    ]

    colors = [model_colors[m] for m in models]
    bars = ax.bar(models, avg_tws, color=colors)

    ax.set_xlabel('Model')
    ax.set_ylabel('Average Total Weighted Score')
    ax.set_title('Average Total Weighted Score Comparison')
    ax.set_ylim(0, max(avg_tws) * 1.1)

    # Add value labels on bars
    for bar, tws in zip(bars, avg_tws):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            bar.get_height(),
            f'{tws:.4f}',
            ha='center',
            va='bottom',
            fontsize=10
        )

    plt.tight_layout()
    tws_chart_path = os.path.join(VISUALIZATIONS_DIR, 'tws_comparison_chart.png')
    plt.savefig(tws_chart_path, bbox_inches='tight')
    plt.close()
    print(f"TWS comparison chart saved to {tws_chart_path}")


# ============================================================================
# MARKDOWN REPORT GENERATION
# ============================================================================

def generate_markdown_report(sensitivity_results, trial_df, summary_df, models_results):
    """Generate comprehensive markdown report."""
    print("\n" + "=" * 60)
    print("GENERATING MARKDOWN REPORT")
    print("=" * 60)

    report_path = os.path.join(RESULTS_DIR, 'sensitivity_report.md')

    report = []

    # Header
    report.append("# Performance Sensitivity Analysis Report")
    report.append("")
    report.append(f"**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    report.append("")
    report.append("---")
    report.append("")

    # Executive Summary
    report.append("## Executive Summary")
    report.append("")
    report.append("This report presents a comprehensive sensitivity analysis comparing three machine learning models:")
    report.append("")
    report.append("- **XGBOrdinal**: XGBoost-based ordinal classifier")
    report.append("- **LightGBM**: Light Gradient Boosting Machine")
    report.append("- **CatBoost**: Categorical Boosting")
    report.append("")
    report.append(
        "The analysis evaluates model performance using weighted metrics across 8 different weight distribution trials.")
    report.append("")

    # Best Model
    best_model = max(
        sensitivity_results['model_summary'].items(),
        key=lambda x: x[1]['avg_total_weighted_score']
    )
    report.append(
        f"**Best Performing Model:** {best_model[0]} (Average Total Weighted Score: {best_model[1]['avg_total_weighted_score']:.4f})")
    report.append("")

    report.append("---")
    report.append("")

    # Methodology
    report.append("## Methodology")
    report.append("")
    report.append("### Data Preprocessing")
    report.append("")
    report.append(f"- **Dataset:** `dataset_selective_classes.csv`")
    report.append(f"- **Target Column:** `{TARGET_COLUMN}`")
    report.append(f"- **Valid Classes:** {VALID_CLASSES}")
    report.append(f"- **Feature Selection:** Applied from `best_feature_subset.pkl`")
    report.append(f"- **Validation:** {N_FOLDS}-Fold Stratified Cross Validation")
    report.append(f"- **Sample Weights:** Global balanced class weights applied per fold")
    report.append("")

    report.append("### Evaluation Metrics")
    report.append("")
    report.append("| Metric | Description |")
    report.append("|--------|-------------|")
    report.append("| **CS (Criterion Score)** | CV-Averaged raw score obtained from model evaluation |")
    report.append("| **CW (Criterion Weight)** | Weight assigned to each criterion (0-1) |")
    report.append("| **WCS (Weighted Criterion Score)** | CS × CW - Adjusted score based on weight |")
    report.append("| **TWS (Total Weighted Score)** | Sum of all WCS values for a trial |")
    report.append("")

    report.append("### Weight Distribution Trials")
    report.append("")
    report.append("| Trial | Accuracy | Precision | Recall | F1-Score | Description |")
    report.append("|-------|----------|-----------|--------|----------|-------------|")
    for trial in WEIGHT_TRIALS:
        w = trial['weights']
        desc = trial['name'].split(': ')[1] if ': ' in trial['name'] else trial['name']
        report.append(
            f"| {trial['name'].split(':')[0].strip()} | {w[0]:.2f} | {w[1]:.2f} | {w[2]:.2f} | {w[3]:.2f} | {desc} |")
    report.append("")

    report.append("---")
    report.append("")

    # Model Performance
    report.append("## Model Performance")
    report.append("")
    report.append("### Base Metrics (CV-Averaged, Unweighted)")
    report.append("")
    report.append("| Model | Accuracy | Precision | Recall | F1-Score |")
    report.append("|-------|----------|-----------|--------|----------|")
    for model_name, metrics in models_results.items():
        report.append(
            f"| {model_name} | {metrics['Accuracy']:.4f} | {metrics['Precision']:.4f} | {metrics['Recall']:.4f} | {metrics['F1-Score']:.4f} |")
    report.append("")

    report.append("---")
    report.append("")

    # Sensitivity Analysis Results
    report.append("## Sensitivity Analysis Results")
    report.append("")
    report.append("### Trial-by-Trial Results")
    report.append("")

    for trial in sensitivity_results['trials']:
        report.append(f"#### {trial['name']}")
        report.append("")
        report.append(f"**Weights:** {trial['weights']}")
        report.append("")
        report.append("| Model | Accuracy WCS | Precision WCS | Recall WCS | F1-Score WCS | Total Weighted Score |")
        report.append("|-------|--------------|---------------|------------|--------------|---------------------|")
        for model_name in sensitivity_results['models']:
            m = trial['model_results'][model_name]
            report.append(
                f"| {model_name} | {m['Accuracy']['WCS']:.4f} | {m['Precision']['WCS']:.4f} | "
                f"{m['Recall']['WCS']:.4f} | {m['F1-Score']['WCS']:.4f} | {m['Total_Weighted_Score']:.4f} |"
            )
        report.append("")

    report.append("---")
    report.append("")

    # Model Summary
    report.append("## Model Summary (Average Across All Trials)")
    report.append("")
    report.append(
        "| Model | Avg Accuracy WCS | Avg Precision WCS | Avg Recall WCS | Avg F1-Score WCS | Avg Total Weighted Score |")
    report.append(
        "|-------|------------------|-------------------|----------------|------------------|-------------------------|")
    for model_name in sensitivity_results['models']:
        s = sensitivity_results['model_summary'][model_name]
        report.append(
            f"| {model_name} | {s['avg_wcs_by_criterion']['Accuracy']:.4f} | "
            f"{s['avg_wcs_by_criterion']['Precision']:.4f} | {s['avg_wcs_by_criterion']['Recall']:.4f} | "
            f"{s['avg_wcs_by_criterion']['F1-Score']:.4f} | {s['avg_total_weighted_score']:.4f} |"
        )
    report.append("")

    # Visualizations
    report.append("---")
    report.append("")
    report.append("## Visualizations")
    report.append("")

    report.append("### 1. Trial Comparison Bar Chart")
    report.append("")
    report.append("WCS values across all trials for each model and criterion.")
    report.append("")
    report.append(f"![Trial Comparison Bar Chart](visualizations/trial_comparison_bar.png)")
    report.append("")

    report.append("### 2. Model Performance Radar Chart")
    report.append("")
    report.append("Performance profiles for each model across all criteria.")
    report.append("")
    report.append(f"![Model Radar Chart](visualizations/model_radar_chart.png)")
    report.append("")

    report.append("### 3. WCS Heatmap")
    report.append("")
    report.append("Heatmap showing Total Weighted Score and Average WCS values.")
    report.append("")
    report.append(f"![WCS Heatmap](visualizations/wcs_heatmap.png)")
    report.append("")

    report.append("### 4. Average WCS Bar Chart")
    report.append("")
    report.append("Average WCS by model and criterion.")
    report.append("")
    report.append(f"![Average WCS Bar Chart](visualizations/avg_wcs_bar_chart.png)")
    report.append("")

    report.append("### 5. Total Weighted Score Comparison")
    report.append("")
    report.append("Comparison of average total weighted scores across models.")
    report.append("")
    report.append(f"![TWS Comparison Chart](visualizations/tws_comparison_chart.png)")
    report.append("")

    report.append("---")
    report.append("")

    # Conclusion
    report.append("## Conclusion")
    report.append("")

    # Find best model for each trial
    trial_rankings = []
    for trial in sensitivity_results['trials']:
        rankings = sorted(
            [(m, trial['model_results'][m]['Total_Weighted_Score']) for m in sensitivity_results['models']],
            key=lambda x: x[1],
            reverse=True
        )
        trial_rankings.append({
            'trial': trial['name'],
            'rankings': rankings
        })

    # Count wins
    model_wins = {m: 0 for m in sensitivity_results['models']}
    for tr in trial_rankings:
        model_wins[tr['rankings'][0][0]] += 1

    report.append("### Trial Rankings")
    report.append("")
    report.append("| Trial | 1st Place | 2nd Place | 3rd Place |")
    report.append("|-------|-----------|-----------|-----------|")
    for tr in trial_rankings:
        rankings = tr['rankings']
        report.append(
            f"| {tr['trial'].split(':')[0].strip()} | {rankings[0][0]} ({rankings[0][1]:.4f}) | "
            f"{rankings[1][0]} ({rankings[1][1]:.4f}) | {rankings[2][0]} ({rankings[2][1]:.4f}) |"
        )
    report.append("")

    report.append("### Win Count by Model")
    report.append("")
    report.append("| Model | Wins |")
    report.append("|-------|------|")
    for model_name, wins in sorted(model_wins.items(), key=lambda x: x[1], reverse=True):
        report.append(f"| {model_name} | {wins} |")
    report.append("")

    report.append(
        f"**Overall Winner:** {max(model_wins.items(), key=lambda x: x[1])[0]} with {max(model_wins.values())} wins")
    report.append("")

    report.append("---")
    report.append("")
    report.append("*This report was automatically generated by the sensitivity analysis script.*")

    # Write report
    with open(report_path, 'w') as f:
        f.write('\n'.join(report))

    print(f"Markdown report saved to {report_path}")

    return report_path


# ============================================================================
# MAIN EXECUTION
# ============================================================================

def main():
    """Main execution function."""
    print("\n" + "=" * 60)
    print("PERFORMANCE SENSITIVITY ANALYSIS")
    print("=" * 60)
    print(f"Start Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")

    # Step 1: Load and preprocess data
    print("\n" + "=" * 60)
    print("STEP 1: LOADING AND PREPROCESSING DATA")
    print("=" * 60)

    data = load_and_preprocess_data()

    # Step 2: Load best hyperparameters for XGBOrdinal
    print("\n" + "=" * 60)
    print("STEP 2: LOADING BEST HYPERPARAMETERS")
    print("=" * 60)

    if not os.path.exists(TUNED_ORDINAL_PATH):
        raise FileNotFoundError(f"Tuned ordinal model file not found at {TUNED_ORDINAL_PATH}")

    with open(TUNED_ORDINAL_PATH, 'rb') as f:
        tuned_data = pickle.load(f)

    best_params = tuned_data.get('best_params')
    if not best_params:
        raise ValueError("Best parameters not found in the tuned model file.")

    print(f"Loaded XGBOrdinal Parameters: {best_params}")

    # Step 3: Run Cross Validation
    print("\n" + "=" * 60)
    print("STEP 3: RUNNING CROSS VALIDATION")
    print("=" * 60)

    models_results = run_cross_validation(data, best_params)

    # Step 4: Run sensitivity analysis
    print("\n" + "=" * 60)
    print("STEP 4: RUNNING SENSITIVITY ANALYSIS")
    print("=" * 60)

    sensitivity_results = run_sensitivity_analysis(models_results)

    # Step 5: Export results
    print("\n" + "=" * 60)
    print("STEP 5: EXPORTING RESULTS")
    print("=" * 60)

    trial_df, summary_df = export_results(sensitivity_results, models_results)

    # Step 6: Generate visualizations
    print("\n" + "=" * 60)
    print("STEP 6: GENERATING VISUALIZATIONS")
    print("=" * 60)

    generate_visualizations(sensitivity_results, trial_df, summary_df)

    # Step 7: Generate markdown report
    print("\n" + "=" * 60)
    print("STEP 7: GENERATING MARKDOWN REPORT")
    print("=" * 60)

    report_path = generate_markdown_report(sensitivity_results, trial_df, summary_df, models_results)

    # Completion
    print("\n" + "=" * 60)
    print("ANALYSIS COMPLETE")
    print("=" * 60)
    print(f"End Time: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}")
    print(f"\nOutput files:")
    print(f"  - Report: {report_path}")
    print(f"  - Trial Results: {os.path.join(RESULTS_DIR, 'trial_results.csv')}")
    print(f"  - Model Comparison: {os.path.join(RESULTS_DIR, 'model_comparison.csv')}")
    print(f"  - Visualizations: {VISUALIZATIONS_DIR}/")
    print("\n" + "=" * 60)


if __name__ == "__main__":
    main()