import os
import pickle
import warnings
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import xgboost as xgb

from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.feature_selection import SelectFromModel, VarianceThreshold
from sklearn.metrics import f1_score, classification_report, accuracy_score
from sklearn.utils.class_weight import compute_sample_weight
from sklearn.ensemble import RandomForestClassifier

# Suppress warnings
warnings.filterwarnings('ignore')

# --- Configuration ---
RESULTS_DIR = '../results/feature_selection'
MODELS_DIR = '../models/feature_selection'
os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Data Config
DATASET_PATH = '../dataset/dataset_selective_data.csv'
TARGET_COLUMN = 'Carcinogenicity'
EXCLUDE_COLUMNS = ['CID']
VALID_CLASSES = ['Group 1', 'Group 2', 'Group 3']

# Clipping
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15


def get_correlated_features_to_drop(df, threshold=0.95):
    """
    Finds highly correlated features and marks one for dropping.
    Returns a list of column names to drop.
    """
    corr_matrix = df.corr().abs()
    # Select upper triangle of correlation matrix
    upper = corr_matrix.where(np.triu(np.ones(corr_matrix.shape), k=1).astype(bool))
    # Find features with correlation greater than threshold
    to_drop = [column for column in upper.columns if any(upper[column] > threshold)]
    return to_drop


def evaluate_model(X_train, X_test, y_train, y_test, label_encoder, strategy_name):
    """
    Trains a standardized XGBoost model and returns metrics.
    Uses robust parameters suitable for small datasets (low depth, high child weight).
    """
    # Calculate sample weights
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)

    # Define a robust model configuration
    # (Using fixed robust params for fair comparison, avoiding heavy tuning time)
    clf = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=len(label_encoder.classes_),
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1,
        # Conservative parameters to prevent overfitting on small data
        max_depth=4,
        min_child_weight=5,
        subsample=0.8,
        colsample_bytree=0.8,
        learning_rate=0.05,
        n_estimators=200
    )

    clf.fit(X_train, y_train, sample_weight=sample_weights)
    y_pred = clf.predict(X_test)

    # Metrics
    f1_macro = f1_score(y_test, y_pred, average='macro')
    acc = accuracy_score(y_test, y_pred)

    return {
        'Strategy': strategy_name,
        'Feature_Count': X_train.shape[1],
        'Accuracy': acc,
        'F1_Macro': f1_macro
    }


def main():
    print("--- Feature Selection Comparison for XGBoost ---")

    # --- 1. Load Data ---
    print(f"Loading data from {DATASET_PATH}...")
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: File not found at {DATASET_PATH}.")
        return

    df = pd.read_csv(DATASET_PATH)
    df = df[df[TARGET_COLUMN] != 'No data'].copy()
    df = df[df[TARGET_COLUMN].isin(VALID_CLASSES)].copy()

    X = df.drop(columns=EXCLUDE_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # Clipping
    X.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE, inplace=True)

    # Encode Target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    # --- 2. Train/Test Split ---
    # Split ONCE. Feature selection must be calculated inside the loop or on train set only
    # to avoid data leakage.
    X_train_full, X_test_full, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    print(f"Data Shape: {X.shape}")
    print(f"Train: {X_train_full.shape} | Test: {X_test_full.shape}")

    results = []
    feature_masks = {}  # To store which columns are kept

    # --- Strategy 1: Baseline (All Features) ---
    print("\n[1/4] Evaluating Baseline (All Features)...")
    res = evaluate_model(X_train_full, X_test_full, y_train, y_test, le, "Baseline (All Features)")
    results.append(res)
    feature_masks['Baseline'] = X_train_full.columns.tolist()

    # --- Strategy 2: Low Variance Filter ---
    # Removes features that have almost the same value in all samples
    print("\n[2/4] Evaluating Variance Threshold...")
    selector = VarianceThreshold(threshold=0.01)  # Adjust threshold based on data scale
    X_train_var = selector.fit_transform(X_train_full)
    X_test_var = selector.transform(X_test_full)

    # Get feature names
    selected_cols_var = X_train_full.columns[selector.get_support()]

    res = evaluate_model(X_train_var, X_test_var, y_train, y_test, le, "Variance Threshold")
    results.append(res)
    feature_masks['Variance'] = selected_cols_var.tolist()
    print(f"   Removed {X_train_full.shape[1] - len(selected_cols_var)} low variance features.")

    # --- Strategy 3: Correlation Filter ---
    # Removes one of any pair highly correlated (redundant info)
    print("\n[3/4] Evaluating Correlation Filter...")
    # Calculate correlation on Train set only to prevent leakage
    cols_to_drop = get_correlated_features_to_drop(X_train_full, threshold=0.90)

    X_train_corr = X_train_full.drop(columns=cols_to_drop)
    X_test_corr = X_test_full.drop(columns=cols_to_drop)

    res = evaluate_model(X_train_corr, X_test_corr, y_train, y_test, le, "Correlation Filter")
    results.append(res)
    feature_masks['Correlation'] = X_train_corr.columns.tolist()
    print(f"   Removed {len(cols_to_drop)} correlated features.")

    # --- Strategy 4: Model-Based Selection (Feature Importance) ---
    # Uses a model (RandomForest or XGBoost) to select top features
    print("\n[4/4] Evaluating Model-Based Selection (Top 50 Features)...")

    # Use a robust model to find importances
    selector_model = RandomForestClassifier(n_estimators=100, random_state=42, n_jobs=-1)
    selector_model.fit(X_train_full, y_train)

    # Select top features (e.g., top 50 or features with importance > threshold)
    # Here we use SelectFromModel which selects based on importance weights
    sfm = SelectFromModel(selector_model, max_features=50, threshold=-np.inf)
    X_train_model = sfm.fit_transform(X_train_full, y_train)
    X_test_model = sfm.transform(X_test_full)

    selected_cols_model = X_train_full.columns[sfm.get_support()]

    res = evaluate_model(X_train_model, X_test_model, y_train, y_test, le, "Model-Based (Top 50)")
    results.append(res)
    feature_masks['ModelBased'] = selected_cols_model.tolist()
    print(f"   Selected {X_train_model.shape[1]} features based on importance.")

    # --- 3. Compare and Save Results ---
    print("\n" + "=" * 30)
    print("COMPARISON RESULTS")
    print("=" * 30)

    results_df = pd.DataFrame(results)
    print(results_df[['Strategy', 'Feature_Count', 'F1_Macro', 'Accuracy']])

    # Save comparison table
    results_df.to_csv(os.path.join(RESULTS_DIR, 'feature_selection_comparison.csv'), index=False)

    # Plot Comparison
    plt.figure(figsize=(10, 6))
    sns.barplot(data=results_df, x='Strategy', y='F1_Macro', palette='viridis')
    plt.title('Feature Selection Strategy Comparison (F1 Macro)')
    plt.xticks(rotation=15)
    plt.ylabel('F1 Macro Score')
    plt.ylim(0, 1)  # Adjust based on expected scores
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.tight_layout()
    plt.savefig(os.path.join(RESULTS_DIR, 'selection_comparison_plot.png'))
    plt.close()

    # Identify Best Strategy
    best_row = results_df.loc[results_df['F1_Macro'].idxmax()]
    best_strategy = best_row['Strategy']

    print(f"\nBest Strategy: {best_strategy} (F1 Macro: {best_row['F1_Macro']:.4f})")

    # Save the selected feature list for the best strategy
    best_feature_list = feature_masks[best_row['Strategy'].split(' ')[0]]  # Extracting key from name

    save_payload = {
        'best_strategy': best_strategy,
        'metrics': best_row.to_dict(),
        'selected_features': best_feature_list
    }

    save_path = os.path.join(MODELS_DIR, 'best_feature_subset.pkl')
    with open(save_path, 'wb') as f:
        pickle.dump(save_payload, f)

    print(f"Best feature list saved to: {save_path}")
    print("You can now load this list in your main training script to use only these features.")


if __name__ == "__main__":
    main()