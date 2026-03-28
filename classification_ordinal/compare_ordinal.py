import os
import pickle
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.utils.class_weight import compute_sample_weight

# Attempt to import XGBOrdinal
# Note: This requires the 'xgbordinal' package.
# Install via: pip install xgbordinal
try:
    from xgbordinal import XGBOrdinal
except ImportError:
    print("ERROR: 'xgbordinal' package not found.")
    print("Please install it using: pip install xgbordinal")
    exit()

# Suppress warnings
warnings.filterwarnings('ignore')

# --- Configuration ---
RESULTS_DIR = '../results/ordinal_comparison'
MODELS_DIR = '../models/hyperparameter_tuning'  # Directory where the standard model is saved
# Path to the feature selection output
FEATURE_SUBSET_PATH = '../models/feature_selection/best_feature_subset.pkl'

os.makedirs(RESULTS_DIR, exist_ok=True)

# Data Config (Same as original script)
DATASET_PATH = '../dataset/dataset_selective_classes.csv'
TARGET_COLUMN = 'Carcinogenicity'
EXCLUDE_COLUMNS = ['CID']
VALID_CLASSES = ['Group 1', 'Group 2', 'Group 3']
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15

# Define the Ordinal Mapping
# Group 3 (No evidence) < Group 2 (Some evidence) < Group 1 (Enough evidence)
ORDINAL_MAPPING = {
    'Group 3': 0,
    'Group 2': 1,
    'Group 1': 2
}


def evaluate_model(y_true, y_pred, model_name, labels_order):
    """
    Calculates standard classification metrics plus MAE for ordinal context.
    """
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')

    # Ordinal Metric: Mean Absolute Error (treats classes as integers 0,1,2)
    # We map string labels to integers for MAE calculation
    y_true_int = pd.Series(y_true).map(ORDINAL_MAPPING)
    y_pred_int = pd.Series(y_pred).map(ORDINAL_MAPPING)
    mae = mean_absolute_error(y_true_int, y_pred_int)

    print(f"\n--- {model_name} Performance ---")
    print(f"Accuracy: {acc:.4f}")
    print(f"F1 Macro: {f1_macro:.4f}")
    print(f"F1 Weighted: {f1_weighted:.4f}")
    print(f"Mean Absolute Error (Ordinal): {mae:.4f}")

    print("\nClassification Report:")
    print(classification_report(y_true, y_pred, target_names=labels_order))

    return {
        'Model': model_name,
        'Accuracy': acc,
        'F1 Macro': f1_macro,
        'F1 Weighted': f1_weighted,
        'MAE (Ordinal)': mae
    }


def plot_comparison_confusion_matrices(cm_standard, cm_ordinal, labels, save_path):
    """
    Plots two confusion matrices side by side.
    """
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Standard XGBoost
    sns.heatmap(cm_standard, annot=True, fmt='d', cmap='Blues', ax=axes[0],
                xticklabels=labels, yticklabels=labels)
    axes[0].set_title('Standard XGBoost (Multiclass)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    # Ordinal XGBoost
    sns.heatmap(cm_ordinal, annot=True, fmt='d', cmap='Greens', ax=axes[1],
                xticklabels=labels, yticklabels=labels)
    axes[1].set_title('XGBOrdinal (Ordinal)')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    print("--- Comparing Standard XGBoost vs. XGBOrdinal ---")

    # --- 1. Load and Preprocess Data ---
    print(f"Loading data from {DATASET_PATH}...")
    df = pd.read_csv(DATASET_PATH)
    df = df[df[TARGET_COLUMN] != 'No data'].copy()
    df = df[df[TARGET_COLUMN].isin(VALID_CLASSES)].copy()

    X = df.drop(columns=EXCLUDE_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # --- 1b. Apply Feature Selection Subset ---
    # We load the best feature subset identified in the feature_selection.py script
    if os.path.exists(FEATURE_SUBSET_PATH):
        try:
            with open(FEATURE_SUBSET_PATH, 'rb') as f:
                subset_data = pickle.load(f)

            selected_features = subset_data.get('selected_features', [])

            if selected_features:
                # Filter X to keep only the selected features that exist in the dataframe
                valid_features = [f for f in selected_features if f in X.columns]
                X = X[valid_features]
                print(f"Applied feature subset from {FEATURE_SUBSET_PATH}")
                print(f"Strategy used: {subset_data.get('best_strategy', 'Unknown')}")
                print(f"Using {len(valid_features)} features.")
            else:
                print("Warning: Feature subset file loaded but no features found inside. Using all features.")
        except Exception as e:
            print(f"Error loading feature subset: {e}. Proceeding with all features.")
    else:
        print(f"Feature subset file not found at {FEATURE_SUBSET_PATH}. Using all features.")

    # Clipping
    X.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE, inplace=True)

    # --- 2. Train/Test Split ---
    # We use the same random_state=42 to ensure we get the EXACT same split
    # as the hyperparameter_tuning.py script.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    print(f"Data split complete. Test set size: {X_test.shape[0]}")

    # --- 3. Evaluate Standard Tuned XGBoost ---
    standard_model_path = os.path.join(MODELS_DIR, 'tuned_xgboost_balanced_weights.pkl')

    if not os.path.exists(standard_model_path):
        print(f"ERROR: Standard model not found at {standard_model_path}")
        print("Please run 'hyperparameter_tuning.py' first to generate the baseline model.")
        return

    with open(standard_model_path, 'rb') as f:
        saved_data = pickle.load(f)

    standard_model = saved_data['model']
    le = saved_data['label_encoder']

    # Important: Check if the loaded model was trained on the same features
    model_features = saved_data.get('feature_names', [])
    if model_features:
        current_features = X_test.columns.tolist()
        if current_features != model_features:
            print("WARNING: Feature mismatch between saved model and current dataset subset.")
            print("Ensure you ran hyperparameter_tuning.py with the same feature_subset file.")
            # Attempt to align columns anyway to prevent crash
            X_test = X_test[[c for c in model_features if c in current_features]]

    # Ensure labels are in the correct order for reporting
    # (LabelEncoder sorts alphabetically: Group 1, Group 2, Group 3)
    class_labels = le.classes_

    print("\nEvaluating Standard Tuned XGBoost...")
    y_pred_standard = standard_model.predict(X_test)
    # Decode predictions back to strings for consistent evaluation
    y_pred_standard_labels = le.inverse_transform(y_pred_standard)

    metrics_standard = evaluate_model(y_test, y_pred_standard_labels, "Standard XGBoost", class_labels)
    cm_standard = confusion_matrix(y_test, y_pred_standard_labels, labels=class_labels)

    # --- 4. Train and Evaluate Tuned XGBOrdinal ---
    print("\nPreparing data for XGBOrdinal...")

    # XGBOrdinal requires integer targets 0..K-1 representing the order.
    # We map y_train and y_test using our custom ORDINAL_MAPPING.
    y_train_ordinal = y_train.map(ORDINAL_MAPPING)
    y_test_ordinal = y_test.map(ORDINAL_MAPPING)

    # Calculate sample weights for ordinal data
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train_ordinal)

    # Parameter Grid for Ordinal Tuning
    # We use a grid similar to the standard model, but remove multi:softprob specific params
    param_dist_ordinal = {
        'n_estimators': [100, 200, 300, 500],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7, 10],
        'min_child_weight': [1, 3, 5],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.2],
        'reg_alpha': [0, 0.01, 0.1],
        'reg_lambda': [1, 1.5, 2.0]
    }

    # Initialize Ordinal Model
    # XGBOrdinal handles the objective function internally
    xgb_ordinal_clf = XGBOrdinal(random_state=42, n_jobs=-1)

    # CV Strategy
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    # Setup Search
    # We optimize for MAE (Mean Absolute Error) as it penalizes larger errors more,
    # which is appropriate for ordinal scales (e.g., predicting Group 1 instead of Group 3
    # is a larger error than predicting Group 2 instead of Group 3).
    # Note: scoring='neg_mean_absolute_error' is used because sklearn maximizes score.
    print("\nStarting Hyperparameter Search for XGBOrdinal...")
    random_search_ordinal = RandomizedSearchCV(
        estimator=xgb_ordinal_clf,
        param_distributions=param_dist_ordinal,
        n_iter=100,
        scoring='neg_mean_absolute_error',
        cv=cv_strategy,
        verbose=1,
        random_state=42,
        return_train_score=True
    )

    random_search_ordinal.fit(X_train, y_train_ordinal,
                              # sample_weight=sample_weights
                              )

    print("\nTuning Complete for XGBOrdinal.")
    print(f"Best Parameters: {random_search_ordinal.best_params_}")
    print(f"Best CV Score (Negative MAE): {random_search_ordinal.best_score_:.4f}")

    # Predict with Best Ordinal Model
    best_ordinal_model = random_search_ordinal.best_estimator_
    y_pred_ordinal_int = best_ordinal_model.predict(X_test)

    # Map integer predictions back to class names for reporting
    # Inverse mapping: 0->Group 3, 1->Group 2, 2->Group 1
    inv_mapping = {v: k for k, v in ORDINAL_MAPPING.items()}
    y_pred_ordinal_labels = pd.Series(y_pred_ordinal_int).map(inv_mapping)

    metrics_ordinal = evaluate_model(y_test, y_pred_ordinal_labels, "XGBOrdinal", class_labels)
    cm_ordinal = confusion_matrix(y_test, y_pred_ordinal_labels, labels=class_labels)

    # --- 5. Save and Visualize Comparison ---

    # Save Metrics Comparison
    metrics_df = pd.DataFrame([metrics_standard, metrics_ordinal])
    metrics_df.to_csv(os.path.join(RESULTS_DIR, 'model_comparison_metrics.csv'), index=False)
    print(f"\nMetrics saved to {RESULTS_DIR}/model_comparison_metrics.csv")

    # Plot Confusion Matrices
    plot_comparison_confusion_matrices(
        cm_standard, cm_ordinal, class_labels,
        os.path.join(RESULTS_DIR, 'confusion_matrix_comparison.png')
    )
    print(f"Confusion matrices saved to {RESULTS_DIR}/confusion_matrix_comparison.png")

    # Save Ordinal Model
    ordinal_save_path = os.path.join(MODELS_DIR, 'tuned_xgbordinal.pkl')
    with open(ordinal_save_path, 'wb') as f:
        pickle.dump({
            'model': best_ordinal_model,
            'ordinal_mapping': ORDINAL_MAPPING,
            'feature_names': X.columns.tolist(),
            'best_params': random_search_ordinal.best_params_
        }, f)
    print(f"Ordinal model saved to {ordinal_save_path}")


if __name__ == "__main__":
    main()