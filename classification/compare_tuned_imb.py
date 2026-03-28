import os
import pickle
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
import xgboost as xgb
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, precision_score,
                             recall_score)
from sklearn.model_selection import RandomizedSearchCV, StratifiedKFold, train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.utils.class_weight import compute_sample_weight

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore')

# --- Configuration ---
RESULTS_DIR = '../results/comparison_tuned'
MODELS_DIR = '../models/comparison_tuned'
# Path to the feature selection output from the previous script
FEATURE_SUBSET_PATH = '../models/feature_selection/best_feature_subset.pkl'

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Clipping values
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15

# Dataset Config
DATASET_PATH = '../dataset/dataset_selective_classes.csv'
TARGET_COLUMN = 'Carcinogenicity'
EXCLUDE_COLUMNS = ['CID']
VALID_CLASSES = ['Group 1', 'Group 2', 'Group 3']

# Tuning Config
N_ITER_SEARCH = 100
CV_SPLITS = 5


def load_and_preprocess_data(selected_features=None):
    """
    Loads and preprocesses the dataset.
    If selected_features list is provided, filters X to keep only those features.
    Returns train/test splits.
    """
    print(f"Loading data from {DATASET_PATH}...")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"File not found at {DATASET_PATH}.")

    df = pd.read_csv(DATASET_PATH)
    df = df[df[TARGET_COLUMN] != 'No data'].copy()
    df = df[df[TARGET_COLUMN].isin(VALID_CLASSES)].copy()

    X = df.drop(columns=EXCLUDE_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # --- FEATURE SELECTION APPLICATION ---
    if selected_features:
        # Ensure we only keep features that actually exist in X (safety check)
        valid_features = [f for f in selected_features if f in X.columns]
        missing = len(selected_features) - len(valid_features)
        if missing > 0:
            print(f"Warning: {missing} selected features were not found in the dataset.")

        X = X[valid_features]
        print(f"Applied feature selection: Using {X.shape[1]} features.")
    else:
        print("No feature subset applied: Using all features.")

    # Clipping
    X.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE, inplace=True)

    # Encoding Target
    label_encoder = LabelEncoder()
    y_encoded = label_encoder.fit_transform(y)

    # Train/Test Split
    X_train, X_test, y_train, y_test = train_test_split(
        X, y_encoded, test_size=0.2, random_state=42, stratify=y_encoded
    )

    return X_train, X_test, y_train, y_test, label_encoder


def get_param_grid():
    """Returns the hyperparameter grid."""
    # Note: Parameters are set to conservative values suitable for small datasets
    return {
        'n_estimators': [100, 200, 300, 500],
        'learning_rate': [0.01, 0.05, 0.1, 0.2],
        'max_depth': [3, 5, 7, 10],
        'min_child_weight': [5, 10, 20],
        'subsample': [0.6, 0.8, 1.0],
        'colsample_bytree': [0.6, 0.8, 1.0],
        'gamma': [0, 0.1, 0.2],
        'reg_alpha': [0, 0.01, 0.1],
        'reg_lambda': [1, 1.5, 2.0]
    }


def run_experiment(X_train, y_train, X_test, y_test, label_encoder,
                   use_weights=False, n_iter=N_ITER_SEARCH):
    """
    Runs a single RandomizedSearchCV experiment.
    Returns the best model, metrics dict, and the history dataframe.
    """
    exp_name = "Weighted" if use_weights else "Unweighted"
    print(f"\n--- Running Experiment: {exp_name} ---")

    # Calculate weights if needed
    fit_params = {}
    if use_weights:
        sample_weights = compute_sample_weight(class_weight='balanced', y=y_train)
        fit_params['sample_weight'] = sample_weights

    # Base Model
    xgb_clf = xgb.XGBClassifier(
        objective='multi:softprob',
        num_class=len(label_encoder.classes_),
        eval_metric='mlogloss',
        random_state=42,
        n_jobs=-1
    )

    # CV Strategy
    cv_strategy = StratifiedKFold(n_splits=CV_SPLITS, shuffle=True, random_state=42)

    # Search
    random_search = RandomizedSearchCV(
        estimator=xgb_clf,
        param_distributions=get_param_grid(),
        n_iter=n_iter,
        scoring='f1_macro',
        cv=cv_strategy,
        verbose=1,
        random_state=42,
        return_train_score=True
    )

    random_search.fit(X_train, y_train, **fit_params)

    best_model = random_search.best_estimator_
    y_pred = best_model.predict(X_test)

    # Calculate Metrics
    metrics = {
        'Experiment': exp_name,
        'Best_CV_Score': random_search.best_score_,
        'Test_Accuracy': accuracy_score(y_test, y_pred),
        'Test_F1_Macro': f1_score(y_test, y_pred, average='macro'),
        'Test_F1_Weighted': f1_score(y_test, y_pred, average='weighted'),
        'Test_Precision_Macro': precision_score(y_test, y_pred, average='macro'),
        'Test_Recall_Macro': recall_score(y_test, y_pred, average='macro'),
        'Best_Params': random_search.best_params_
    }

    print(f"{exp_name} Best CV Score: {metrics['Best_CV_Score']:.4f}")
    print(f"{exp_name} Test F1 Macro: {metrics['Test_F1_Macro']:.4f}")

    return best_model, metrics, pd.DataFrame(random_search.cv_results_), y_pred


def plot_comparison_metrics(metrics_weighted, metrics_unweighted, save_path):
    """Plots a bar chart comparing key metrics."""

    labels = ['Accuracy', 'F1 Macro', 'Precision Macro', 'Recall Macro']
    weighted_scores = [
        metrics_weighted['Test_Accuracy'],
        metrics_weighted['Test_F1_Macro'],
        metrics_weighted['Test_Precision_Macro'],
        metrics_weighted['Test_Recall_Macro']
    ]
    unweighted_scores = [
        metrics_unweighted['Test_Accuracy'],
        metrics_unweighted['Test_F1_Macro'],
        metrics_unweighted['Test_Precision_Macro'],
        metrics_unweighted['Test_Recall_Macro']
    ]

    x = range(len(labels))
    width = 0.35

    fig, ax = plt.subplots(figsize=(10, 6))
    rects1 = ax.bar([i - width / 2 for i in x], unweighted_scores, width, label='Unweighted (Default)', color='salmon')
    rects2 = ax.bar([i + width / 2 for i in x], weighted_scores, width, label='Weighted (Balanced)', color='skyblue')

    ax.set_ylabel('Score')
    ax.set_title('Comparison of Tuned Model Performance: Weighted vs Unweighted')
    ax.set_xticks(x)
    ax.set_xticklabels(labels)
    ax.set_ylim(0, 1.1)
    ax.legend()
    ax.grid(axis='y', linestyle='--', alpha=0.7)

    # Add value labels
    ax.bar_label(rects1, fmt='%.3f', padding=3)
    ax.bar_label(rects2, fmt='%.3f', padding=3)

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def plot_comparison_cm(y_test, y_pred_w, y_pred_uw, labels, save_path):
    """Plots side-by-side confusion matrices."""
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # Unweighted CM
    cm_uw = confusion_matrix(y_test, y_pred_uw)
    sns.heatmap(cm_uw, annot=True, fmt='d', cmap='Oranges', ax=axes[0],
                xticklabels=labels, yticklabels=labels)
    axes[0].set_title('Confusion Matrix: Unweighted (Default)')
    axes[0].set_xlabel('Predicted')
    axes[0].set_ylabel('Actual')

    # Weighted CM
    cm_w = confusion_matrix(y_test, y_pred_w)
    sns.heatmap(cm_w, annot=True, fmt='d', cmap='Blues', ax=axes[1],
                xticklabels=labels, yticklabels=labels)
    axes[1].set_title('Confusion Matrix: Weighted (Balanced)')
    axes[1].set_xlabel('Predicted')
    axes[1].set_ylabel('Actual')

    plt.tight_layout()
    plt.savefig(save_path)
    plt.close()


def main():
    print("--- Comparison: Tuned XGBoost (Weighted vs Unweighted) ---")

    # 1. Load Feature Selection Subset (New Step)
    selected_features = None
    if os.path.exists(FEATURE_SUBSET_PATH):
        try:
            with open(FEATURE_SUBSET_PATH, 'rb') as f:
                data = pickle.load(f)
                selected_features = data.get('selected_features', None)
                print(f"Loaded feature subset from {FEATURE_SUBSET_PATH}")
                print(f"Strategy used: {data.get('best_strategy', 'Unknown')}")
                print(f"Feature count: {len(selected_features)}")
        except Exception as e:
            print(f"Error loading feature subset: {e}. Proceeding with all features.")
    else:
        print(f"Feature subset file not found at {FEATURE_SUBSET_PATH}. Using all features.")

    # 2. Data Prep
    X_train, X_test, y_train, y_test, label_encoder = load_and_preprocess_data(selected_features)
    class_names = label_encoder.classes_

    # 3. Run Experiments
    # Experiment A: Unweighted (Standard RandomizedSearch)
    model_uw, metrics_uw, results_uw, y_pred_uw = run_experiment(
        X_train, y_train, X_test, y_test, label_encoder, use_weights=False
    )

    # Experiment B: Weighted (RandomizedSearch with Sample Weights)
    model_w, metrics_w, results_w, y_pred_w = run_experiment(
        X_train, y_train, X_test, y_test, label_encoder, use_weights=True
    )

    # 4. Save Individual CV Results
    results_uw.to_csv(os.path.join(RESULTS_DIR, 'cv_results_unweighted.csv'), index=False)
    results_w.to_csv(os.path.join(RESULTS_DIR, 'cv_results_weighted.csv'), index=False)

    # 5. Generate Comparison Visuals
    print("\nGenerating comparison plots...")

    # Bar Chart of Metrics
    plot_comparison_metrics(metrics_w, metrics_uw,
                            os.path.join(RESULTS_DIR, 'metrics_comparison.png'))

    # Confusion Matrices
    plot_comparison_cm(y_test, y_pred_w, y_pred_uw, class_names,
                       os.path.join(RESULTS_DIR, 'confusion_matrix_comparison.png'))

    # 6. Save Models
    print("Saving models...")

    # Save Unweighted Model
    with open(os.path.join(MODELS_DIR, 'best_model_unweighted.pkl'), 'wb') as f:
        pickle.dump({
            'model': model_uw,
            'label_encoder': label_encoder,
            'feature_names': X_train.columns.tolist(),
            'best_params': metrics_uw['Best_Params']
        }, f)

    # Save Weighted Model
    with open(os.path.join(MODELS_DIR, 'best_model_weighted.pkl'), 'wb') as f:
        pickle.dump({
            'model': model_w,
            'label_encoder': label_encoder,
            'feature_names': X_train.columns.tolist(),
            'best_params': metrics_w['Best_Params']
        }, f)

    # 7. Print Final Summary
    print("\n" + "=" * 50)
    print("FINAL COMPARISON SUMMARY")
    print("=" * 50)

    summary_df = pd.DataFrame([metrics_uw, metrics_w])
    # Drop the params dict for clean printing
    summary_df_display = summary_df.drop(columns=['Best_Params'])
    print(summary_df_display.to_string(index=False))

    print("\nDetailed Classification Report: Unweighted")
    print(classification_report(y_test, y_pred_uw, target_names=class_names))

    print("\nDetailed Classification Report: Weighted")
    print(classification_report(y_test, y_pred_w, target_names=class_names))

    # Save summary to file
    summary_df.to_csv(os.path.join(RESULTS_DIR, 'comparison_summary.csv'), index=False)
    print(f"\nResults saved to {RESULTS_DIR}")


if __name__ == "__main__":
    main()