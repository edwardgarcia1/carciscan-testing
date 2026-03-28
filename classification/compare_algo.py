import pandas as pd
import numpy as np
import xgboost as xgb
import lightgbm as lgb
from catboost import CatBoostClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, classification_report, confusion_matrix)
import pickle
import matplotlib.pyplot as plt
import seaborn as sns
import os

# Attempt to import XGBOrdinal
try:
    from xgbordinal import XGBOrdinal
except ImportError:
    print("ERROR: 'xgbordinal' package not found.")
    print("Please install it using: pip install xgbordinal")
    exit()

# --- Global Configuration ---
RESULTS_DIR = '../results/compare_algo'
MODELS_DIR = '../models/compare_algo'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Clipping values
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15

# --- Dataset Configuration ---
# Using dataset_selective_data.csv as requested
DATASET_PATH = '../dataset/dataset_selective_classes.csv'
TARGET_COLUMN = 'Carcinogenicity'
EXCLUDE_COLUMNS = ['CID']
# Valid classes for the selected dataset (Group 2 Merged)
VALID_CLASSES = ['Group 1', 'Group 2', 'Group 3']

# Ordinal mapping for carcinogenicity classes
# Group 3 (No evidence) < Group 2 (Some evidence) < Group 1 (Enough evidence)
ORDINAL_MAPPING = {
    'Group 3': 0,
    'Group 2': 1,
    'Group 1': 2
}


def train_and_evaluate_model(model, model_name, X_train, X_test, y_train, y_test, label_encoder):
    """
    Trains and evaluates a given model instance.
    """
    print(f"\n{'=' * 60}")
    print(f"TRAINING MODEL: {model_name}")
    print(f"{'=' * 60}")

    # --- 1. Train Model ---
    print(f"Fitting {model_name}...")
    
    # Handle XGBOrdinal separately (requires ordinal encoding)
    if 'XGBOrdinal' in model_name:
        # Convert label encoder encoded labels to ordinal encoding
        inv_label_mapping = dict(zip(label_encoder.transform(label_encoder.classes_), label_encoder.classes_))
        y_train_ordinal = pd.Series(y_train).map(inv_label_mapping).map(ORDINAL_MAPPING)
        model.fit(X_train, y_train_ordinal)
    elif 'CatBoost' in model_name:
        model.fit(X_train, y_train, verbose=False)
    else:
        model.fit(X_train, y_train)

    print("Training complete.")

    # --- 2. Evaluate ---
    if 'XGBOrdinal' in model_name:
        y_pred_ordinal = model.predict(X_test)
        # Convert ordinal predictions back to label encoder encoding
        inv_ordinal_mapping = {v: k for k, v in ORDINAL_MAPPING.items()}
        y_pred_labels = pd.Series(y_pred_ordinal).map(inv_ordinal_mapping)
        y_pred = label_encoder.transform(y_pred_labels)
    else:
        y_pred = model.predict(X_test)

    # CatBoost returns predictions as a column vector (n, 1), need to flatten for metrics
    if isinstance(y_pred, np.ndarray) and len(y_pred.shape) > 1:
        y_pred = y_pred.flatten()

    # Calculate metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision_w = precision_score(y_test, y_pred, average='weighted')
    recall_w = recall_score(y_test, y_pred, average='weighted')
    f1_w = f1_score(y_test, y_pred, average='weighted')

    precision_m = precision_score(y_test, y_pred, average='macro')
    recall_m = recall_score(y_test, y_pred, average='macro')
    f1_m = f1_score(y_test, y_pred, average='macro')

    precision_micro = precision_score(y_test, y_pred, average='micro')
    recall_micro = recall_score(y_test, y_pred, average='micro')
    f1_micro = f1_score(y_test, y_pred, average='micro')

    print(f"\nResults for {model_name}:")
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
    plt.title(f"Confusion Matrix: {model_name}")

    plot_filename = os.path.join(RESULTS_DIR, f"{model_name.replace(' ', '_')}_confusion_matrix.png")
    plt.savefig(plot_filename)
    plt.close()
    print(f"Confusion matrix saved to {plot_filename}")

    # --- 3. Save Model ---
    model_filename = os.path.join(MODELS_DIR, f"{model_name.replace(' ', '_')}.pkl")
    model_data = {
        'model': model,
        'label_encoder': label_encoder,
        'feature_names': X_train.columns.tolist()
    }
    with open(model_filename, 'wb') as f:
        pickle.dump(model_data, f)
    print(f"Model saved to {model_filename}")

    # Return metrics
    return {
        'Model': model_name,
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

    # --- 1. Load and Preprocess Data (Once) ---
    print(f"Loading data from {DATASET_PATH}...")

    if not os.path.exists(DATASET_PATH):
        print(f"Error: File not found at {DATASET_PATH}. Please check the path.")
        exit()

    df = pd.read_csv(DATASET_PATH)
    print(f"Initial dataset shape: {df.shape}")

    # Remove rows with 'No data'
    df = df[df[TARGET_COLUMN] != 'No data'].copy()

    # Filter classes
    df = df[df[TARGET_COLUMN].isin(VALID_CLASSES)].copy()
    print(f"Dataset shape after filtering classes: {df.shape}")

    if df.shape[0] == 0:
        print("Error: No data remaining after filtering.")
        exit()

    # Define features and target
    X = df.drop(columns=EXCLUDE_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Preprocess features (Clip)
    X.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE, inplace=True)

    # Encode Target
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    print("\nTarget variable encoding:")
    class_mapping = dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_)))
    print(class_mapping)

    # Split Data
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )
    print(f"Training set shape: {X_train.shape}")
    print(f"Testing set shape: {X_test.shape}")

    num_classes = len(VALID_CLASSES)

    # --- 2. Define Models ---
    models_to_run = [
        {
            'name': 'XGBoost',
            'instance': xgb.XGBClassifier(
                objective='multi:softprob',
                num_class=num_classes,
                eval_metric='mlogloss',
                random_state=42,
                use_label_encoder=False
            )
        },
        {
            'name': 'LightGBM',
            'instance': lgb.LGBMClassifier(
                objective='multiclass',
                num_class=num_classes,
                metric='multi_logloss',
                random_state=42,
                verbose=-1  # Suppress verbose training output
            )
        },
        {
            'name': 'CatBoost',
            'instance': CatBoostClassifier(
                loss_function='MultiClass',
                classes_count=num_classes,
                eval_metric='Accuracy',
                random_state=42,
                verbose=False  # Suppress verbose training output
            )
        },
        {
            'name': 'XGBOrdinal',
            'instance': XGBOrdinal(
                random_state=42,
                n_jobs=-1
            )
        }
    ]

    results_list = []

    # --- 3. Run Experiments ---
    for config in models_to_run:
        metrics = train_and_evaluate_model(
            model=config['instance'],
            model_name=config['name'],
            X_train=X_train,
            X_test=X_test,
            y_train=y_train,
            y_test=y_test,
            label_encoder=label_encoder
        )
        results_list.append(metrics)

    # --- 4. COMPARISON SUMMARY ---
    print("\n" + "=" * 60)
    print("MODEL COMPARISON SUMMARY")
    print("=" * 60)

    df_results = pd.DataFrame(results_list)

    if not df_results.empty:
        display_cols = ['Model', 'Accuracy', 'F1 (Weighted)', 'F1 (Macro)', 'F1 (Micro)']
        print(df_results[display_cols].to_string(index=False))

        comparison_path = os.path.join(RESULTS_DIR, 'model_comparison.csv')
        df_results.to_csv(comparison_path, index=False)
        print(f"\nComparison table saved to {comparison_path}")

        # Plot comparison chart
        metrics_to_plot = ['Accuracy', 'F1 (Weighted)', 'F1 (Macro)', 'F1 (Micro)']
        x = np.arange(len(metrics_to_plot))
        width = 0.2  # Width of bars (adjusted for 4 models)

        fig, ax = plt.subplots(figsize=(12, 7))

        # Plotting bars for each model
        for i, row in df_results.iterrows():
            rects = ax.bar(x + (i * width),
                           [row[m] for m in metrics_to_plot],
                           width,
                           label=row['Model'])
            ax.bar_label(rects, padding=3, fmt='%.3f', fontsize=9)

        ax.set_ylabel('Scores')
        ax.set_title('Algorithm Performance Comparison (dataset_selective_data)')
        ax.set_xticks(x + (width * 1.5))  # Center ticks between bars (adjusted for 4 models)
        ax.set_xticklabels(metrics_to_plot)
        ax.legend(loc='lower right')
        ax.set_ylim(0, 1.15)  # Increased ylim slightly for labels

        plt.tight_layout()
        comparison_plot_path = os.path.join(RESULTS_DIR, 'algo_comparison_chart.png')
        plt.savefig(comparison_plot_path)
        print(f"Comparison chart saved to {comparison_plot_path}")