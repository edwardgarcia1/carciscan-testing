import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.model_selection import StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import f1_score, accuracy_score, classification_report
import matplotlib.pyplot as plt
import seaborn as sns
import os

# --- Global Configuration ---
RESULTS_DIR = '../results/optimal_split'
DATA_PATH = '../dataset/dataset_more.csv'  # Using the dataset with the most raw data
os.makedirs(RESULTS_DIR, exist_ok=True)

# Constants
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15
N_SPLITS = 5


# --- Mapping Strategies ---
# We define how to merge the original 4 groups into fewer classes
# Original groups present in dataset_more.csv: Group 1, Group 2A, Group 2B, Group 3

def get_label_mapping(n_classes):
    """
    Returns a dictionary mapping original labels to new labels based on desired class count.
    """
    if n_classes == 2:
        # Binary: Carcinogenic (1, 2A, 2B) vs Not Classifiable (3)
        return {
            'Group 1': 'Carcinogenic',
            'Group 2A': 'Carcinogenic',
            'Group 2B': 'Carcinogenic',
            'Group 3': 'Not Classifiable'
        }
    elif n_classes == 3:
        # Ternary: Known (1), Suspected (2A+2B), Unknown (3)
        return {
            'Group 1': 'Group 1',
            'Group 2A': 'Group 2',  # Merged
            'Group 2B': 'Group 2',  # Merged
            'Group 3': 'Group 3'
        }
    elif n_classes == 4:
        # Standard: Keep all separate
        return {
            'Group 1': 'Group 1',
            'Group 2A': 'Group 2A',
            'Group 2B': 'Group 2B',
            'Group 3': 'Group 3'
        }
    else:
        raise ValueError(f"Mapping for {n_classes} classes not defined.")


def run_cv_for_split(n_classes, df_base):
    """
    Runs Cross-Validation for a specific number of classes.
    """
    print(f"\n{'=' * 60}")
    print(f"TESTING SPLIT: {n_classes} CLASSES")
    print(f"{'=' * 60}")

    # --- 1. Remap Labels ---
    mapping = get_label_mapping(n_classes)

    df = df_base.copy()
    df['target'] = df['Carcinogenicity'].map(mapping)

    # Drop rows that didn't map (if any)
    df = df.dropna(subset=['target'])

    # Prepare X and y
    X = df.drop(columns=['CID', 'Carcinogenicity', 'target'])
    y = df['target']

    # Clip values
    X.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE, inplace=True)

    # Encode target
    le = LabelEncoder()
    y_encoded = le.fit_transform(y)

    num_classes = len(le.classes_)
    print(f"Class Distribution:\n{y.value_counts(normalize=True).round(3)}")

    # --- 2. Cross Validation ---
    skf = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=42)

    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(X, y_encoded)):
        X_train, X_test = X.iloc[train_idx], X.iloc[test_idx]
        y_train, y_test = y_encoded[train_idx], y_encoded[test_idx]

        # FIX: Removed 'objective' and 'num_class' to let XGBoost auto-detect
        # This ensures predict() returns labels, not probabilities
        model = xgb.XGBClassifier(
            eval_metric='mlogloss',
            random_state=42
        )

        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Calculate Metrics
        acc = accuracy_score(y_test, y_pred)
        f1_macro = f1_score(y_test, y_pred, average='macro')
        f1_weighted = f1_score(y_test, y_pred, average='weighted')

        fold_metrics.append({'acc': acc, 'f1_macro': f1_macro, 'f1_weighted': f1_weighted})

    # --- 3. Aggregate ---
    df_metrics = pd.DataFrame(fold_metrics)

    results = {
        'N Classes': n_classes,
        'Class Names': ", ".join(le.classes_),
        'Samples': len(df),
        'Avg Accuracy': df_metrics['acc'].mean(),
        'Std Accuracy': df_metrics['acc'].std(),
        'Avg F1 (Macro)': df_metrics['f1_macro'].mean(),
        'Std F1 (Macro)': df_metrics['f1_macro'].std(),
        'Avg F1 (Weighted)': df_metrics['f1_weighted'].mean(),
        'Std F1 (Weighted)': df_metrics['f1_weighted'].std()
    }

    print(f"\nResults for {n_classes} Classes:")
    print(f"Macro F1: {results['Avg F1 (Macro)']:.4f} (±{results['Std F1 (Macro)']:.4f})")
    print(f"Accuracy: {results['Avg Accuracy']:.4f} (±{results['Std Accuracy']:.4f})")

    return results


# --- MAIN EXECUTION ---
if __name__ == "__main__":
    # Load the 'More Data' dataset as the base (contains Groups 1, 2A, 2B, 3)
    print(f"Loading base dataset from {DATA_PATH}...")
    try:
        df_base = pd.read_csv(DATA_PATH)
    except FileNotFoundError:
        print("Error: Base dataset not found. Please run the dataset generation script first.")
        exit()

    # Run experiments for 2, 3, and 4 classes
    class_splits = [2, 3, 4]

    all_results = []

    for n in class_splits:
        res = run_cv_for_split(n, df_base)
        all_results.append(res)

    # --- COMPARISON ANALYSIS ---
    print("\n" + "=" * 60)
    print("OPTIMAL SPLIT COMPARISON")
    print("=" * 60)

    df_final = pd.DataFrame(all_results)

    # Save table
    csv_path = os.path.join(RESULTS_DIR, 'optimal_split_comparison.csv')
    df_final.to_csv(csv_path, index=False)
    print(f"Results saved to {csv_path}")

    # Print Summary Table
    print(df_final[['N Classes', 'Samples', 'Avg F1 (Macro)', 'Std F1 (Macro)', 'Class Names']].to_string(index=False))

    # --- PLOTTING ---
    fig, ax1 = plt.subplots(figsize=(10, 6))

    # Bar Plot for F1 Macro
    x_pos = np.arange(len(df_final))
    bars = ax1.bar(x_pos, df_final['Avg F1 (Macro)'],
                   yerr=df_final['Std F1 (Macro)'],
                   capsize=5, color='skyblue', alpha=0.8, label='Avg F1 Macro')

    ax1.set_ylabel('F1 Score (Macro)')
    ax1.set_xlabel('Number of Classes')
    ax1.set_xticks(x_pos)
    ax1.set_xticklabels(df_final['N Classes'])
    ax1.set_ylim(0, 1.0)

    # Add value labels
    for bar in bars:
        yval = bar.get_height()
        ax1.text(bar.get_x() + bar.get_width() / 2, yval + 0.02, f"{yval:.3f}", ha='center', fontweight='bold')

    # Create a secondary y-axis for sample count to show data utilization
    ax2 = ax1.twinx()
    ax2.plot(x_pos, df_final['Samples'], color='red', marker='o', linestyle='--', label='Sample Count')
    ax2.set_ylabel('Sample Count', color='red')
    ax2.tick_params(axis='y', labelcolor='red')

    plt.title('Performance vs. Number of Classes\n(Higher F1 Macro = Better Balance)')
    fig.tight_layout()

    plot_path = os.path.join(RESULTS_DIR, 'optimal_split_chart.png')
    plt.savefig(plot_path)
    print(f"Comparison chart saved to {plot_path}")

    # --- RECOMMENDATION ---
    print("\n--- CONCLUSION ---")
    best_idx = df_final['Avg F1 (Macro)'].idxmax()
    best_row = df_final.loc[best_idx]
    print(f"Optimal Split: {best_row['N Classes']} Classes")
    print(f"Configuration: {best_row['Class Names']}")
    print(f"Performance: F1 Macro = {best_row['Avg F1 (Macro)']:.4f}")
    print("\nReasoning:")
    print(
        " - 2 Classes: Highest accuracy usually, but loses granularity (cannot distinguish between Known and Suspected).")
    print(
        " - 3 Classes: Often the best balance. Merges 2A/2B (which are chemically similar) while keeping Group 1 distinct.")
    print(
        " - 4 Classes: Most granular, but hardest to predict. Low F1-Macro indicates the model struggles to distinguish 2A from 2B.")