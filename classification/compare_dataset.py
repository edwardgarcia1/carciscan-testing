import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os

from sklearn.utils import compute_sample_weight

# --- Global Configuration ---
RESULTS_DIR = '../results/compare_dataset'
MODELS_DIR = '../models/compare_dataset'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Clipping values
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15


def train_and_evaluate(config):
    """
    Trains and evaluates an XGBoost model based on the provided configuration dictionary.
    """
    print(f"\n{'=' * 60}")
    print(f"RUNNING EXPERIMENT: {config['name']}")
    print(f"{'=' * 60}")

    # --- 1. Load Data ---
    print(f"Loading data from {config['path']}...")
    try:
        df = pd.read_csv(config['path'])
    except FileNotFoundError:
        print(f"Error: File not found at {config['path']}. Skipping this experiment.")
        return None

    print(f"Initial dataset shape: {df.shape}")

    # Remove rows with 'No data' in the target column
    df = df[df[config['target_column']] != 'No data'].copy()

    # --- FILTER CLASSES ---
    # Filter to keep only the valid classes defined in the config
    df = df[df[config['target_column']].isin(config['valid_classes'])].copy()
    print(f"Dataset shape after filtering classes: {df.shape}")

    if df.shape[0] == 0:
        print("Error: No data remaining after filtering. Check valid_classes config.")
        return None

    # Define features (X) and target (y)
    X = df.drop(columns=config['exclude_columns'] + [config['target_column']])
    y = df[config['target_column']]

    # --- 2. Preprocess ---
    X.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE, inplace=True)

    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("\nTarget variable encoding:")
    class_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    print(class_mapping)

    # --- 3. Split Data ---
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")

    # --- 4. Train Model ---
    weights = compute_sample_weight(
        class_weight='balanced',
        y=y_train
    )
    num_classes = len(config['valid_classes'])
    model = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=num_classes,
        eval_metric='mlogloss',
        random_state=42
    )

    print("Training XGBoost model...")
    model.fit(X_train, y_train,sample_weight=weights)
    print("Training complete.")

    # --- 5. Evaluate ---
    y_pred = model.predict(X_test)

    # Calculate metrics with different averages
    accuracy = accuracy_score(y_test, y_pred)

    # Weighted, Macro, and Micro averages
    precision_w = precision_score(y_test, y_pred, average='weighted')
    recall_w = recall_score(y_test, y_pred, average='weighted')
    f1_w = f1_score(y_test, y_pred, average='weighted')

    precision_m = precision_score(y_test, y_pred, average='macro')
    recall_m = recall_score(y_test, y_pred, average='macro')
    f1_m = f1_score(y_test, y_pred, average='macro')

    precision_micro = precision_score(y_test, y_pred, average='micro')
    recall_micro = recall_score(y_test, y_pred, average='micro')
    f1_micro = f1_score(y_test, y_pred, average='micro')

    print(f"\nResults for {config['name']}:")
    print(f"Accuracy: {accuracy:.4f}")
    print(f"Weighted -> Precision: {precision_w:.4f} | Recall: {recall_w:.4f} | F1: {f1_w:.4f}")
    print(f"Macro    -> Precision: {precision_m:.4f} | Recall: {recall_m:.4f} | F1: {f1_m:.4f}")
    print(f"Micro    -> Precision: {precision_micro:.4f} | Recall: {recall_micro:.4f} | F1: {f1_micro:.4f}")

    # Classification Report
    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

    # Confusion Matrix Plot
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=label_encoder.classes_,
                yticklabels=label_encoder.classes_)
    plt.xlabel('Predicted Label')
    plt.ylabel('True Label')
    plt.title(f"Confusion Matrix: {config['name']}")

    plot_filename = os.path.join(RESULTS_DIR, f"{config['name'].replace(' ', '_')}_confusion_matrix.png")
    plt.savefig(plot_filename)
    plt.close()
    print(f"Confusion matrix saved to {plot_filename}")

    # --- 6. Save Model ---
    model_filename = os.path.join(MODELS_DIR, f"{config['name'].replace(' ', '_')}.pkl")
    model_data = {
        'model': model,
        'label_encoder': label_encoder,
        'feature_names': X.columns.tolist()
    }
    with open(model_filename, 'wb') as f:
        pickle.dump(model_data, f)
    print(f"Model saved to {model_filename}")

    # Return metrics for comparison
    return {
        'Experiment': config['name'],
        'Samples': len(df),
        'Class Count': num_classes,
        'Accuracy': accuracy,
        'F1 (Weighted)': f1_w,
        'F1 (Macro)': f1_m,
        'F1 (Micro)': f1_micro,
        'Precision (Weighted)': precision_w,
        'Recall (Weighted)': recall_w,
        'Precision (Macro)': precision_m,
        'Recall (Macro)': recall_m
    }


# --- MAIN EXECUTION ---
if __name__ == "__main__":

    # Define your 4 experiments here
    experiments = [
        {
            'name': 'Group 2 Separate + No indication -> Group 3',
            'path': '../dataset/dataset_more.csv',
            'target_column': 'Carcinogenicity',
            'exclude_columns': ['CID'],
            'valid_classes': ['Group 1', 'Group 2A', 'Group 2B', 'Group 3']
        },
        {
            'name': 'Group 2 Separate + No indication -> Dropped',
            'path': '../dataset/dataset_less.csv',
            'target_column': 'Carcinogenicity',
            'exclude_columns': ['CID'],
            'valid_classes': ['Group 1', 'Group 2A', 'Group 2B', 'Group 3']
        },
        {
            'name': 'Group 2 Merged + No indication -> Group 3',
            'path': '../dataset/dataset_selective_classes.csv',
            'target_column': 'Carcinogenicity',
            'exclude_columns': ['CID'],
            # Valid classes for merged groups
            'valid_classes': ['Group 1', 'Group 2', 'Group 3']
        },
        {
            'name': 'Group 2 Merged + No indication -> Dropped',
            'path': '../dataset/dataset_selective_data.csv',
            'target_column': 'Carcinogenicity',
            'exclude_columns': ['CID'],
            # Valid classes for merged groups
            'valid_classes': ['Group 1', 'Group 2', 'Group 3']
        }
    ]

    results_list = []

    for exp in experiments:
        if not os.path.exists(exp['path']):
            print(f"WARNING: Dataset not found at {exp['path']}. Please update the path in the script.")
            results_list.append({
                'Experiment': exp['name'] + " (File Missing)",
                'Samples': 0, 'Class Count': len(exp['valid_classes']),
                'Accuracy': 0, 'F1 (Weighted)': 0, 'F1 (Macro)': 0, 'F1 (Micro)': 0,
                'Precision (Weighted)': 0, 'Recall (Weighted)': 0,
                'Precision (Macro)': 0, 'Recall (Macro)': 0
            })
        else:
            metrics = train_and_evaluate(exp)
            if metrics:
                results_list.append(metrics)

    # --- COMPARISON SUMMARY ---
    print("\n" + "=" * 60)
    print("COMPARISON SUMMARY")
    print("=" * 60)

    df_results = pd.DataFrame(results_list)

    if not df_results.empty:
        display_cols = ['Experiment', 'Samples', 'Accuracy', 'F1 (Weighted)', 'F1 (Macro)', 'F1 (Micro)']
        print(df_results[display_cols].to_string(index=False))

        comparison_path = os.path.join(RESULTS_DIR, 'model_comparison.csv')
        df_results.to_csv(comparison_path, index=False)
        print(f"\nComparison table saved to {comparison_path}")

        # Plot comparison chart
        plt.figure(figsize=(14, 8))  # Increased figure size for 4 bars

        metrics_to_plot = ['Accuracy', 'F1 (Weighted)', 'F1 (Macro)', 'F1 (Micro)']

        x = np.arange(len(metrics_to_plot))
        width = 0.2  # Reduced width to fit 4 bars

        fig, ax = plt.subplots(figsize=(14, 8))

        # Plotting bars for each experiment
        for i, row in df_results.iterrows():
            rects = ax.bar(x + (i * width),
                           [row[m] for m in metrics_to_plot],
                           width,
                           label=row['Experiment'])
            ax.bar_label(rects, padding=3, fmt='%.2f', fontsize=8)

        ax.set_ylabel('Scores')
        ax.set_title('Model Performance Comparison (Imbalance Metrics)')
        ax.set_xticks(x + width * 1.5)  # Center ticks
        ax.set_xticklabels(metrics_to_plot)
        ax.legend(loc='lower right')
        ax.set_ylim(0, 1.1)

        plt.tight_layout()
        comparison_plot_path = os.path.join(RESULTS_DIR, 'dataset_comparison_chart.png')
        plt.savefig(comparison_plot_path)
        print(f"Comparison chart saved to {comparison_plot_path}")