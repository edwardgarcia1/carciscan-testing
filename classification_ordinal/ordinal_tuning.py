import os
import pickle
import warnings

import matplotlib.pyplot as plt
import pandas as pd
import seaborn as sns
from sklearn.metrics import (accuracy_score, classification_report,
                             confusion_matrix, f1_score, mean_absolute_error)
from sklearn.model_selection import StratifiedKFold, train_test_split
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

# --- Configuration ---
RESULTS_DIR = '../results/ordinal_tuning'
MODELS_DIR = '../models/ordinal_tuning'
FEATURE_SUBSET_PATH = '../models/feature_selection/best_feature_subset.pkl'

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

# Data Config
DATASET_PATH = '../dataset/dataset_selective_classes.csv'
TARGET_COLUMN = 'Carcinogenicity'
EXCLUDE_COLUMNS = ['CID']
VALID_CLASSES = ['Group 1', 'Group 2', 'Group 3']
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15

# Ordinal Mapping
ORDINAL_MAPPING = {
    'Group 3': 0,
    'Group 2': 1,
    'Group 1': 2
}

# Hyperparameter Configurations (6 configs as specified)
CONFIGURATIONS = {
    'Default': {
        'learning_rate': 0.3,
        'max_depth': 6,
        'n_estimators': 100,
        'subsample': 1.0,
        'colsample_bytree': 1.0
    },
    'Slow Learning': {
        'learning_rate': 0.01,
        'max_depth': 6,
        'n_estimators': 100,
        'subsample': 0.8,
        'colsample_bytree': 0.8
    },
    'High Regularization': {
        'learning_rate': 0.1,
        'max_depth': 6,
        'n_estimators': 300,
        'subsample': 0.5,
        'colsample_bytree': 0.5
    },
    'Shallow Trees': {
        'learning_rate': 0.1,
        'max_depth': 3,
        'n_estimators': 200,
        'subsample': 0.9,
        'colsample_bytree': 0.9
    },
    'Deep Trees': {
        'learning_rate': 0.05,
        'max_depth': 8,
        'n_estimators': 500,
        'subsample': 0.6,
        'colsample_bytree': 0.6
    }
}


def evaluate_model(y_true, y_pred, model_name, labels_order):
    """
    Calculates standard classification metrics plus MAE for ordinal context.
    """
    acc = accuracy_score(y_true, y_pred)
    f1_macro = f1_score(y_true, y_pred, average='macro')
    f1_weighted = f1_score(y_true, y_pred, average='weighted')

    # Ordinal Metric: Mean Absolute Error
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


def plot_param_relationships(results_df, save_path):
    """
    Plots the average F1 score for each unique parameter value.
    Shows relationships between parameters and performance.
    """
    # Get parameter columns (exclude metadata columns)
    param_cols = ['config', 'mean_f1', 'std_f1', 'best_model_idx']
    valid_params = [col for col in results_df.columns if col not in param_cols]

    # Create subplots for each parameter
    n_params = len(valid_params)
    fig, axs = plt.subplots(2, (n_params + 1) // 2, figsize=(5 * ((n_params + 1) // 2), 10))
    if n_params == 1:
        axs = [axs]
    elif n_params == 2:
        axs = axs.flatten()
    else:
        axs = axs.flatten()

    for i, param in enumerate(valid_params):
        # Group by parameter value and calculate mean F1
        plot_df = results_df.copy()
        
        # Convert to numeric if needed
        try:
            plot_df[param] = pd.to_numeric(plot_df[param], errors='coerce')
            plot_df = plot_df.dropna(subset=[param])
        except:
            continue

        # Group by parameter and calculate mean/std F1
        aggregated_df = plot_df.groupby(param).agg({
            'mean_f1': 'mean',
            'std_f1': 'mean'
        }).reset_index()
        aggregated_df = aggregated_df.sort_values(param)

        # Plot with error bars
        axs[i].errorbar(
            aggregated_df[param],
            aggregated_df['mean_f1'],
            yerr=aggregated_df['std_f1'],
            fmt='o-',
            markersize=8,
            capsize=5
        )
        axs[i].set_title(f'Avg F1 vs {param}')
        axs[i].set_xlabel(param)
        axs[i].set_ylabel('Mean F1 Macro (CV)')
        axs[i].grid(True, alpha=0.3)

    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Parameter relationship plots saved to {save_path}")


def plot_config_comparison(results_df, save_path):
    """
    Creates a bar chart comparing all configurations by their mean F1 score.
    """
    # Sort by mean F1
    sorted_df = results_df.sort_values('mean_f1', ascending=False)

    plt.figure(figsize=(12, 6))
    bars = plt.bar(range(len(sorted_df)), sorted_df['mean_f1'], 
                   yerr=sorted_df['std_f1'], capsize=5, color='steelblue', alpha=0.7)
    
    plt.xticks(range(len(sorted_df)), sorted_df['config'], rotation=45, ha='right')
    plt.ylabel('Mean F1 Macro (CV)')
    plt.title('Configuration Comparison - Average F1 Score')
    plt.grid(True, axis='y', alpha=0.3)
    
    # Add value labels on bars
    for i, (idx, row) in enumerate(sorted_df.iterrows()):
        plt.text(i, row['mean_f1'] + 0.01, f"{row['mean_f1']:.3f}", 
                 ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    plt.savefig(save_path, dpi=150)
    plt.close()
    print(f"Configuration comparison plot saved to {save_path}")


def main():
    print("--- Hyperparameter Tuning for XGBOrdinal (Grid-based) ---")

    # --- 1. Load and Preprocess Data ---
    print(f"\nLoading data from {DATASET_PATH}...")
    if not os.path.exists(DATASET_PATH):
        print(f"ERROR: File not found at {DATASET_PATH}.")
        return

    df = pd.read_csv(DATASET_PATH)
    df = df[df[TARGET_COLUMN] != 'No data'].copy()
    df = df[df[TARGET_COLUMN].isin(VALID_CLASSES)].copy()

    X = df.drop(columns=EXCLUDE_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # --- 1b. Apply Feature Selection Subset ---
    if os.path.exists(FEATURE_SUBSET_PATH):
        try:
            with open(FEATURE_SUBSET_PATH, 'rb') as f:
                subset_data = pickle.load(f)

            selected_features = subset_data.get('selected_features', [])

            if selected_features:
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
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Data split complete. Train: {X_train.shape[0]}, Test: {X_test.shape[0]}")

    # --- 3. Prepare Ordinal Targets ---
    y_train_ordinal = y_train.map(ORDINAL_MAPPING)
    y_test_ordinal = y_test.map(ORDINAL_MAPPING)

    # Calculate sample weights
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_train_ordinal)

    # --- 4. Cross-Validation Setup ---
    cv_strategy = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    class_labels = sorted(y_train.unique())

    # --- 5. Grid-based Hyperparameter Tuning ---
    print("\n" + "="*60)
    print("Starting Grid-based Hyperparameter Tuning for XGBOrdinal")
    print("="*60)

    results_list = []

    for config_name, params in CONFIGURATIONS.items():
        print(f"\n{'-'*40}")
        print(f"Testing Configuration: {config_name}")
        print(f"Params: {params}")
        print(f"{'-'*40}")

        cv_scores = []
        cv_f1_scores = []

        # 5-fold CV
        for fold, (train_idx, val_idx) in enumerate(cv_strategy.split(X_train, y_train_ordinal)):
            X_fold_train = X_train.iloc[train_idx]
            X_fold_val = X_train.iloc[val_idx]
            y_fold_train = y_train_ordinal.iloc[train_idx]
            y_fold_val = y_train_ordinal.iloc[val_idx]
            weights_fold_train = sample_weights[train_idx]

            # Initialize model with config parameters
            model = XGBOrdinal(
                random_state=42,
                n_jobs=-1,
                **params
            )

            # Train with sample weights
            model.fit(
                X_fold_train, y_fold_train,
                sample_weight=weights_fold_train
            )

            # Predict on validation fold
            y_pred_val = model.predict(X_fold_val)

            # Calculate F1 Macro
            f1 = f1_score(y_fold_val, y_pred_val, average='macro')
            cv_scores.append(f1)
            cv_f1_scores.append(f1)

            print(f"  Fold {fold + 1}: F1 Macro = {f1:.4f}")

        # Calculate mean and std F1 for this configuration
        mean_f1 = float(pd.Series(cv_f1_scores).mean())
        std_f1 = float(pd.Series(cv_f1_scores).std())

        print(f"\n  Configuration {config_name}:")
        print(f"  Mean F1 Macro (CV): {mean_f1:.4f} (+/- {std_f1:.4f})")

        # Store results
        results_list.append({
            'config': config_name,
            'learning_rate': params['learning_rate'],
            'max_depth': params['max_depth'],
            'n_estimators': params['n_estimators'],
            'subsample': params['subsample'],
            'colsample_bytree': params['colsample_bytree'],
            'mean_f1': mean_f1,
            'std_f1': std_f1,
            'best_model_idx': 0  # Placeholder
        })

    # --- 6. Create Results DataFrame ---
    results_df = pd.DataFrame(results_list)

    # --- 7. Save CV Results ---
    results_df.to_csv(os.path.join(RESULTS_DIR, 'cv_results.csv'), index=False)
    print(f"\nCV results saved to {RESULTS_DIR}/cv_results.csv")

    # --- 8. Plot Results ---
    plot_param_relationships(
        results_df,
        os.path.join(RESULTS_DIR, 'param_relationships.png')
    )

    plot_config_comparison(
        results_df,
        os.path.join(RESULTS_DIR, 'config_comparison.png')
    )

    # --- 9. Select Best Configuration ---
    best_idx = results_df['mean_f1'].idxmax()
    best_config_name = results_df.loc[best_idx, 'config']
    best_params = CONFIGURATIONS[best_config_name]

    print("\n" + "="*60)
    print(f"BEST CONFIGURATION: {best_config_name}")
    print(f"Mean F1 Macro (CV): {results_df.loc[best_idx, 'mean_f1']:.4f}")
    print(f"Params: {best_params}")
    print("="*60)

    # --- 10. Train Final Model with Best Configuration ---
    print(f"\nTraining final model with best configuration: {best_config_name}")

    final_model = XGBOrdinal(
        random_state=42,
        n_jobs=-1,
        **best_params
    )

    final_model.fit(
        X_train, y_train_ordinal,
        sample_weight=sample_weights
    )

    # --- 11. Evaluate on Test Set ---
    print("\n--- Final Test Set Evaluation ---")
    y_pred_test_int = final_model.predict(X_test)

    # Map integer predictions back to class names
    inv_mapping = {v: k for k, v in ORDINAL_MAPPING.items()}
    y_pred_test_labels = pd.Series(y_pred_test_int).map(inv_mapping)

    metrics = evaluate_model(y_test, y_pred_test_labels, f"XGBOrdinal ({best_config_name})", class_labels)

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred_test_labels, labels=class_labels)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues',
                xticklabels=class_labels, yticklabels=class_labels)
    plt.title(f"Confusion Matrix - XGBOrdinal ({best_config_name})")
    plt.xlabel("Predicted")
    plt.ylabel("Actual")
    plt.savefig(os.path.join(RESULTS_DIR, 'test_confusion_matrix.png'))
    plt.close()
    print(f"Confusion matrix saved to {RESULTS_DIR}/test_confusion_matrix.png")

    # --- 12. Save Best Model ---
    model_save_path = os.path.join(MODELS_DIR, 'best_xgbordinal.pkl')
    with open(model_save_path, 'wb') as f:
        pickle.dump({
            'model': final_model,
            'ordinal_mapping': ORDINAL_MAPPING,
            'feature_names': X.columns.tolist(),
            'best_config': best_config_name,
            'best_params': best_params,
            'cv_results': results_df.to_dict('records')
        }, f)
    print(f"\nBest model saved to {model_save_path}")

    print("\n" + "="*60)
    print("Tuning Complete!")
    print("="*60)


if __name__ == "__main__":
    main()
