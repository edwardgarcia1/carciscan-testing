import os
import pickle
import warnings

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from imblearn.over_sampling import SMOTE
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

# Attempt to import XGBOrdinal
try:
    from xgbordinal import XGBOrdinal
except ImportError:
    print("ERROR: 'xgbordinal' package not found.")
    print("Please install it using: pip install xgbordinal")
    exit()

# Suppress warnings
warnings.filterwarnings('ignore')

RESULTS_DIR = '../results/compare_imbalance_techniques'
MODELS_DIR = '../models/compare_imbalance_techniques'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Clipping values
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15

# Define the Ordinal Mapping
# Group 3 (No evidence) < Group 2 (Some evidence) < Group 1 (Enough evidence)
ORDINAL_MAPPING = {
    'Group 3': 0,
    'Group 2': 1,
    'Group 1': 2
}


def train_and_evaluate_strategy(X_train, X_test, y_train, y_test, strategy_name, label_encoder, feature_names):
    """
    Trains and evaluates an XGBOrdinal model with a specific imbalance handling strategy.
    """
    print(f"\n{'=' * 60}")
    print(f"RUNNING STRATEGY: {strategy_name}")
    print(f"{'=' * 60}")

    num_classes = len(label_encoder.classes_)

    # --- 1. Handle Data based on Strategy ---
    sample_weights = None
    current_X_train = X_train
    current_y_train = y_train

    if strategy_name == 'Baseline (No Handling)':
        # Do nothing, use raw data (XGBOrdinal handles NaNs natively)
        pass

    elif strategy_name == 'Balanced Sample Weights':
        # Calculate weights (XGBOrdinal handles NaNs natively)
        sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    elif strategy_name == 'SMOTE Oversampling':
        print("Imputing missing values for SMOTE...")
        imputer = SimpleImputer(strategy='median')

        # Fit imputer on train data and transform
        # Note: We use np.array for imputer output
        X_train_imputed = imputer.fit_transform(X_train)

        # Apply SMOTE on imputed data
        smote = SMOTE(random_state=42)
        current_X_train, current_y_train = smote.fit_resample(X_train_imputed, y_train)
        print(f"Training shape after SMOTE resampling: {current_X_train.shape}")

        # Recalculate sample weights for the resampled data
        sample_weights = compute_sample_weight(class_weight='balanced', y=current_y_train)

        # Note: We train the model on 'current_X_train' (imputed).
        # XGBOrdinal can still handle NaNs in X_test if they exist,
        # but ideally X_test should be imputed similarly if we want strict consistency.
        # For this comparison, we rely on XGBOrdinal's native NaN handling for the Test set
        # to keep the "Test set" identical across strategies.

    else:
        print(f"Unknown strategy: {strategy_name}")
        return None

    # Convert y_train and y_test (encoded integers) to class names, then to ordinal integers
    y_train_names = label_encoder.inverse_transform(y_train)
    y_test_names = label_encoder.inverse_transform(y_test)
    y_train_ordinal = pd.Series(y_train_names).map(ORDINAL_MAPPING)
    y_test_ordinal = pd.Series(y_test_names).map(ORDINAL_MAPPING)

    # For SMOTE strategy, convert the resampled y_train to ordinal
    if strategy_name == 'SMOTE Oversampling':
        y_train_ordinal = pd.Series(label_encoder.inverse_transform(current_y_train)).map(ORDINAL_MAPPING)

    # --- 2. Train Model ---
    model = XGBOrdinal(random_state=42, n_jobs=-1)

    # Fit model
    # We pass the potentially modified current_X_train (which is numpy array for SMOTE)
    model.fit(current_X_train, y_train_ordinal, sample_weight=sample_weights, verbose=False)
    print("Training complete.")

    # --- 3. Evaluate ---
    # We evaluate on the ORIGINAL X_test (which might have NaNs)
    # XGBOrdinal handles NaNs in the test set automatically.
    y_pred_int = model.predict(X_test)

    # Map integer predictions back to class names for reporting
    inv_mapping = {v: k for k, v in ORDINAL_MAPPING.items()}
    y_pred = pd.Series(y_pred_int).map(inv_mapping)

    # Calculate metrics using string class names
    accuracy = accuracy_score(y_test_names, y_pred)
    f1_w = f1_score(y_test_names, y_pred, average='weighted')
    f1_m = f1_score(y_test_names, y_pred, average='macro')

    # Get per-class precision, recall, and f1-score
    precision_per_class = precision_score(y_test_names, y_pred, average=None)
    recall_per_class = recall_score(y_test_names, y_pred, average=None)
    f1_per_class = f1_score(y_test_names, y_pred, average=None)

    print(f"Accuracy: {accuracy:.4f} | F1 (Macro): {f1_m:.4f} | F1 (Weighted): {f1_w:.4f}")

    # Print per-class metrics
    print("\nPer-Class Metrics:")
    print("-" * 60)
    for i, class_name in enumerate(label_encoder.classes_):
        print(f"{class_name}:")
        print(f"  Precision: {precision_per_class[i]:.4f}")
        print(f"  Recall:    {recall_per_class[i]:.4f}")
        print(f"  F1-Score:  {f1_per_class[i]:.4f}")
    print("-" * 60)

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test_names, y_pred, target_names=label_encoder.classes_))

    # Confusion Matrix Plot
    cm = confusion_matrix(y_test_names, y_pred, labels=label_encoder.classes_)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f"Confusion Matrix: {strategy_name}")

    plot_filename = os.path.join(RESULTS_DIR, f"{strategy_name.replace(' ', '_')}_confusion_matrix.png")
    plt.savefig(plot_filename)
    plt.close()

    # Save Model
    model_filename = os.path.join(MODELS_DIR, f"{strategy_name.replace(' ', '_')}.pkl")
    model_data = {
        'model': model,
        'ordinal_mapping': ORDINAL_MAPPING,
        'feature_names': feature_names
    }
    with open(model_filename, 'wb') as f:
        pickle.dump(model_data, f)

    # Return metrics dictionary
    return {
        'Strategy': strategy_name,
        'Accuracy': accuracy,
        'F1 (Weighted)': f1_w,
        'F1 (Macro)': f1_m,
        'Group 1 Precision': precision_per_class[0] if num_classes > 0 else 0,
        'Group 1 Recall': recall_per_class[0] if num_classes > 0 else 0,
        'Group 1 F1-Score': f1_per_class[0] if num_classes > 0 else 0,
        'Group 2 Precision': precision_per_class[1] if num_classes > 1 else 0,
        'Group 2 Recall': recall_per_class[1] if num_classes > 1 else 0,
        'Group 2 F1-Score': f1_per_class[1] if num_classes > 1 else 0,
        'Group 3 Precision': precision_per_class[2] if num_classes > 2 else 0,
        'Group 3 Recall': recall_per_class[2] if num_classes > 2 else 0,
        'Group 3 F1-Score': f1_per_class[2] if num_classes > 2 else 0
    }


# --- MAIN EXECUTION ---
if __name__ == "__main__":

    # --- Configuration for the specific dataset ---
    dataset_config = {
        'name': 'Selective Data (Merged Groups)',
        'path': '../dataset/dataset_selective_classes.csv',
        'target_column': 'Carcinogenicity',
        'exclude_columns': ['CID'],
        'valid_classes': ['Group 1', 'Group 2', 'Group 3']
    }

    # --- 1. Load and Preprocess Data Once ---
    print(f"Loading data from {dataset_config['path']}...")

    if not os.path.exists(dataset_config['path']):
        print(f"ERROR: File not found at {dataset_config['path']}. Please check the path.")
        exit()

    df = pd.read_csv(dataset_config['path'])
    df = df[df[dataset_config['target_column']] != 'No data'].copy()
    df = df[df[dataset_config['target_column']].isin(dataset_config['valid_classes'])].copy()

    if df.empty:
        print("Error: No data remaining after filtering.")
        exit()

    X = df.drop(columns=dataset_config['exclude_columns'] + [dataset_config['target_column']])
    y = df[dataset_config['target_column']]

    # Clipping
    X.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE, inplace=True)

    # Encoding
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("Class Mapping:", dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    print(f"Train shape: {X_train.shape} | Test shape: {X_test.shape}")
    print(f"NaNs in Train: {X_train.isna().sum().sum()} | NaNs in Test: {X_test.isna().sum().sum()}")

    # --- 2. Define Strategies to Compare ---
    strategies = [
        'Baseline (No Handling)',
        'Balanced Sample Weights',
        'SMOTE Oversampling'
    ]

    results_list = []

    # --- 3. Run Experiments ---
    for strategy in strategies:
        metrics = train_and_evaluate_strategy(
            X_train, X_test, y_train, y_test,
            strategy, label_encoder, X.columns.tolist()
        )
        if metrics:
            results_list.append(metrics)

    # --- 4. COMPARISON SUMMARY ---
    print("\n" + "=" * 60)
    print("STRATEGY COMPARISON SUMMARY")
    print("=" * 60)

    df_results = pd.DataFrame(results_list)

    if not df_results.empty:
        # Display comprehensive metrics including precision, recall, and f1-score for each class
        display_cols = ['Strategy', 'Accuracy', 'F1 (Macro)', 'F1 (Weighted)',
                        'Group 1 Precision', 'Group 1 Recall', 'Group 1 F1-Score',
                        'Group 2 Precision', 'Group 2 Recall', 'Group 2 F1-Score',
                        'Group 3 Precision', 'Group 3 Recall', 'Group 3 F1-Score']
        print(df_results[display_cols].to_string(index=False))

        comparison_path = os.path.join(RESULTS_DIR, 'imbalance_strategy_comparison.csv')
        df_results.to_csv(comparison_path, index=False)
        print(f"\nComparison table saved to {comparison_path}")

        # --- 5. Plot Comparison Chart ---
        plt.figure(figsize=(14, 8))

        # Include precision, recall, and f1-score for all classes
        metrics_to_plot = ['Accuracy', 'F1 (Macro)',
                           'Group 1 Precision', 'Group 1 Recall', 'Group 1 F1-Score',
                           'Group 2 Precision', 'Group 2 Recall', 'Group 2 F1-Score',
                           'Group 3 Precision', 'Group 3 Recall', 'Group 3 F1-Score']
        x = np.arange(len(metrics_to_plot))
        width = 0.25

        fig, ax = plt.subplots(figsize=(14, 8))

        for i, row in df_results.iterrows():
            rects = ax.bar(x + (i * width),
                           [row[m] for m in metrics_to_plot],
                           width,
                           label=row['Strategy'])
            ax.bar_label(rects, padding=3, fmt='%.2f', fontsize=8)

        ax.set_ylabel('Scores')
        ax.set_title('Imbalance Handling Strategy Comparison (XGBOrdinal)')
        ax.set_xticks(x + width)
        ax.set_xticklabels(metrics_to_plot, rotation=45, ha='right', fontsize=8)
        ax.legend(loc='lower right', fontsize=8)
        ax.set_ylim(0, 1.1)

        plt.tight_layout()
        comparison_plot_path = os.path.join(RESULTS_DIR, 'imbalance_strategy_chart.png')
        plt.savefig(comparison_plot_path)
        print(f"Comparison chart saved to {comparison_plot_path}")