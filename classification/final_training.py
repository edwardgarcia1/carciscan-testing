import os
import pickle
import warnings

import pandas as pd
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
# Directories
MODELS_DIR = '../models'
FINAL_MODEL_DIR = '../models/final_model'
os.makedirs(FINAL_MODEL_DIR, exist_ok=True)

# File Paths
DATASET_PATH = '../dataset/dataset_selective_classes.csv'
FEATURE_SUBSET_PATH = os.path.join(MODELS_DIR, 'feature_selection/best_feature_subset.pkl')
TUNED_ORDINAL_PATH = os.path.join(MODELS_DIR, 'hyperparameter_tuning/tuned_xgbordinal.pkl')

# Data Config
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


def main():
    print("--- Final Model Training: XGBOrdinal ---")

    # --- 1. Load Dataset ---
    print(f"Loading data from {DATASET_PATH}...")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"Dataset not found at {DATASET_PATH}")

    df = pd.read_csv(DATASET_PATH)
    df = df[df[TARGET_COLUMN] != 'No data'].copy()
    df = df[df[TARGET_COLUMN].isin(VALID_CLASSES)].copy()

    X = df.drop(columns=EXCLUDE_COLUMNS + [TARGET_COLUMN])
    y = df[TARGET_COLUMN]

    # --- 2. Apply Feature Selection ---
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

    # Clipping
    X.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE, inplace=True)

    # --- 3. Prepare Target ---
    # Map string labels to integers (0, 1, 2)
    y_ordinal = y.map(ORDINAL_MAPPING)

    # Calculate weights for the FULL dataset
    sample_weights = compute_sample_weight(class_weight='balanced', y=y_ordinal)

    # --- 4. Load Best Hyperparameters ---
    print("Loading best hyperparameters from tuning phase...")
    if not os.path.exists(TUNED_ORDINAL_PATH):
        raise FileNotFoundError(f"Tuned ordinal model file not found at {TUNED_ORDINAL_PATH}")

    with open(TUNED_ORDINAL_PATH, 'rb') as f:
        tuned_data = pickle.load(f)

    best_params = tuned_data.get('best_params')
    if not best_params:
        raise ValueError("Best parameters not found in the tuned model file.")

    print(f"Loaded Parameters: {best_params}")

    # --- 5. Train Final Model ---
    print("\nTraining final model on full dataset...")

    # Initialize with best params
    final_model = XGBOrdinal(
        **best_params,
        random_state=42,
        n_jobs=-1
    )

    # Fit on ALL data (no train/test split)
    final_model.fit(X, y_ordinal, sample_weight=sample_weights)

    print("Training complete.")

    # --- 6. Save Final Artifacts ---
    save_path = os.path.join(FINAL_MODEL_DIR, 'final_xgbordinal_model.pkl')

    artifact = {
        'model': final_model,
        'feature_names': selected_features,
        'ordinal_mapping': ORDINAL_MAPPING,
        'inv_ordinal_mapping': INV_ORDINAL_MAPPING,
        'best_params': best_params,
        'training_data_shape': X.shape
    }

    with open(save_path, 'wb') as f:
        pickle.dump(artifact, f)

    print(f"\nSuccess! Final model saved to: {save_path}")
    print("You can now load this artifact for inference.")


if __name__ == "__main__":
    main()