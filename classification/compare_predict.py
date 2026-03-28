import os
import pickle
import sys
import warnings
import pandas as pd

# RDKit imports
from rdkit import Chem
from rdkit.Chem import Descriptors
from rdkit.Chem import SaltRemover

# Attempt to import XGBOrdinal so pickle can load the model object
try:
    from xgbordinal import XGBOrdinal
except ImportError:
    print("Warning: 'xgbordinal' package not found. Ordinal models will fail to load.")

# Suppress warnings
warnings.filterwarnings('ignore')

# --- Configuration ---
MODELS_DIR = '../models/'

# List of models to compare.
# Keys are display names, values are the filenames.
MODEL_CONFIG = {
    'Standard XGBoost': 'hyperparameter_tuning/tuned_xgboost_balanced_weights.pkl',
    'XGBOrdinal': 'hyperparameter_tuning/tuned_xgbordinal.pkl',
    # 'Standard XGBoost': 'comparison_tuned/best_model_unweighted.pkl'
}

# Enforce this specific order in the printed output (Low -> High evidence)
DISPLAY_CLASS_ORDER = ['Group 3', 'Group 2', 'Group 1']

# Constants used during training
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15


def load_all_models(model_dir, model_config):
    """
    Loads multiple model artifacts based on the provided configuration dictionary.
    Returns a dictionary of loaded artifacts.
    """
    loaded_artifacts = {}

    for name, filename in model_config.items():
        path = os.path.join(model_dir, filename)

        if not os.path.exists(path):
            print(f"[Warning] Model file not found: {path}. Skipping.")
            continue

        try:
            with open(path, 'rb') as f:
                artifacts = pickle.load(f)

            # Detect model type
            if 'ordinal_mapping' in artifacts:
                model_type = 'Ordinal'
                # Pre-compute inverse mapping for faster decoding
                artifacts['inv_mapping'] = {v: k for k, v in artifacts['ordinal_mapping'].items()}
            elif 'label_encoder' in artifacts:
                model_type = 'Standard'
            else:
                model_type = 'Unknown'

            loaded_artifacts[name] = {
                'data': artifacts,
                'type': model_type,
                'path': path
            }
            print(f"Loaded [{name}] ({model_type} Model)")

        except Exception as e:
            print(f"[Error] Failed to load {name}: {e}")

    return loaded_artifacts


def calculate_rdkit_descriptors(smiles):
    """
    Calculates RDKit descriptors from a canonical, salt-stripped molecule.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False, None, {name: None for name, _ in Descriptors._descList}

        # Strip salts
        remover = SaltRemover.SaltRemover()
        mol = remover.StripMol(mol, dontRemoveEverything=True)

        # If stripping removed everything, revert to original
        if mol.GetNumAtoms() == 0:
            mol = Chem.MolFromSmiles(smiles)

        # Canonicalize
        canonical_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        mol_canon = Chem.MolFromSmiles(canonical_smiles)

        if mol_canon is None:
            return False, None, {name: None for name, _ in Descriptors._descList}

        # Calculate Descriptors
        descriptors = {name: fn(mol_canon) for name, fn in Descriptors._descList}
        return True, canonical_smiles, descriptors

    except Exception as e:
        print(f"Error for SMILES '{smiles}': {e}", file=sys.stderr)
        return False, None, {name: None for name, _ in Descriptors._descList}


def predict_and_compare(smiles, loaded_models):
    """
    Calculates descriptors once and runs predictions on all loaded models.
    Prints a comparison table with consistent class ordering.
    """
    # 1. Calculate Descriptors (Shared step)
    success, canonical_smiles, descriptors = calculate_rdkit_descriptors(smiles)

    if not success or descriptors is None:
        print("[Error] Could not process SMILES string into a valid molecule.")
        return

    print(f"\n{'=' * 60}")
    print(f"Input SMILES:     {smiles}")
    print(f"Canonical SMILES: {canonical_smiles}")
    print(f"{'=' * 60}")

    # 2. Iterate through each loaded model
    for model_name, model_info in loaded_models.items():
        artifacts = model_info['data']
        model_type = model_info['type']
        model = artifacts['model']
        expected_features = artifacts['feature_names']

        # Prepare DataFrame (Shared features, but reindex per model just in case)
        X_new = pd.DataFrame([descriptors])
        X_new = X_new.reindex(columns=expected_features, fill_value=0)
        X_new = X_new.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE)

        # Predict
        try:
            pred_encoded = model.predict(X_new)[0]

            # Get probabilities if available
            if hasattr(model, 'predict_proba'):
                pred_probs = model.predict_proba(X_new)[0]
            else:
                pred_probs = None

            # Decode based on model type
            pred_class = "Unknown"
            class_names = []

            if model_type == 'Standard':
                le = artifacts['label_encoder']
                pred_class = le.inverse_transform([pred_encoded])[0]
                class_names = list(le.classes_)

            elif model_type == 'Ordinal':
                inv_map = artifacts['inv_mapping']
                pred_class = inv_map.get(pred_encoded, f"Unknown ID {pred_encoded}")
                # Reconstruct class names in order (0, 1, 2...)
                class_names = [inv_map[i] for i in sorted(inv_map.keys())]

            # 3. Print Results for this model
            print(f"\nModel: {model_name} ({model_type})")
            print(f"Predicted Class: {pred_class}")

            if pred_probs is not None:
                # Create a dictionary mapping Class Name -> Probability
                prob_map = dict(zip(class_names, pred_probs))

                print("Probabilities:")
                # Iterate over the enforced display order
                for cls_name in DISPLAY_CLASS_ORDER:
                    if cls_name in prob_map:
                        prob = prob_map[cls_name]
                        # Simple text bar
                        bar = "█" * int(prob * 20)
                        print(f"  {cls_name:<10}: {prob:.4f}  {bar}")
                    else:
                        # Handle cases where a class might be missing (unlikely but safe)
                        print(f"  {cls_name:<10}: N/A")

            print("-" * 40)

        except Exception as e:
            print(f"\nModel: {model_name}")
            print(f"[Error] Prediction failed: {e}")
            print("-" * 40)


def main():
    print("--- Carcinogenicity Model Comparison Tool ---")
    print("Loading models...")

    # Construct path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    models_path = os.path.join(script_dir, MODELS_DIR)

    # Load all defined models
    loaded_models = load_all_models(models_path, MODEL_CONFIG)

    if not loaded_models:
        print("\nError: No models were loaded. Please check file paths in MODEL_CONFIG.")
        return

    print(f"\n{len(loaded_models)} models ready for comparison.")
    print("Type 'quit' or 'exit' to stop.\n")

    # Interactive Loop
    while True:
        user_input = input("Enter SMILES string: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Exiting predictor.")
            break

        if not user_input:
            continue

        try:
            predict_and_compare(user_input, loaded_models)
        except Exception as e:
            print(f"[Error] An unexpected error occurred: {e}")


if __name__ == "__main__":
    main()