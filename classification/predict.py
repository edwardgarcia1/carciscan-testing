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
MODELS_DIR = '../models/hyperparameter_tuning'
# Change this filename to switch between models
# MODEL_FILE = 'tuned_xgboost_balanced_weights.pkl'  # Standard Model
MODEL_FILE = 'tuned_xgbordinal.pkl'  # Ordinal Model
# MODEL_FILE = 'tuned_xgboost_balanced_weights.pkl'  # Ordinal Model

# Constants used during training
MAX_CLIP_VALUE = 1e15
MIN_CLIP_VALUE = -1e15


def load_model_artifacts(model_path):
    """Loads the pickle file containing the model and preprocessing info."""
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"Model file not found at: {model_path}")

    with open(model_path, 'rb') as f:
        artifacts = pickle.load(f)

    print(f"Model loaded successfully.")

    # Detect model type based on saved keys
    if 'ordinal_mapping' in artifacts:
        print("Model Type Detected: Ordinal Classification (XGBOrdinal)")
    elif 'label_encoder' in artifacts:
        print("Model Type Detected: Standard Classification (XGBoost)")
    else:
        print("Warning: Unknown model artifact structure.")

    return artifacts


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


def predict_from_smiles(smiles, artifacts):
    """
    Takes a SMILES string, calculates descriptors, and runs the model.
    Handles both Standard and Ordinal models.
    """
    model = artifacts['model']
    expected_features = artifacts['feature_names']

    # 1. Calculate Descriptors
    success, canonical_smiles, descriptors = calculate_rdkit_descriptors(smiles)

    if not success or descriptors is None:
        print("[Error] Could not process SMILES string into a valid molecule.")
        return

    # 2. Create DataFrame and Align Features
    X_new = pd.DataFrame([descriptors])
    X_new = X_new.reindex(columns=expected_features, fill_value=0)
    X_new = X_new.clip(lower=MIN_CLIP_VALUE, upper=MAX_CLIP_VALUE)

    # 3. Predict
    pred_encoded = model.predict(X_new)[0]

    # Get probabilities if available
    if hasattr(model, 'predict_proba'):
        pred_probs = model.predict_proba(X_new)[0]
    else:
        pred_probs = None

    # 4. Decode Results (Logic branches based on model type)
    pred_class = "Unknown"
    class_names = []

    # CASE A: Standard Model (uses LabelEncoder)
    if 'label_encoder' in artifacts:
        le = artifacts['label_encoder']
        pred_class = le.inverse_transform([pred_encoded])[0]
        class_names = le.classes_

    # CASE B: Ordinal Model (uses manual mapping dictionary)
    elif 'ordinal_mapping' in artifacts:
        mapping = artifacts['ordinal_mapping']  # e.g. {'Group 3': 0, 'Group 2': 1, ...}

        # Invert mapping for decoding: {0: 'Group 3', 1: 'Group 2', ...}
        inv_mapping = {v: k for k, v in mapping.items()}

        # Decode the integer prediction
        pred_class = inv_mapping.get(pred_encoded, f"Unknown ID {pred_encoded}")

        # Reconstruct class names list in correct order (0, 1, 2...)
        class_names = [inv_mapping[i] for i in sorted(inv_mapping.keys())]

    # 5. Display Results
    print(f"\n--- Prediction Result ---")
    print(f"Input SMILES:    {smiles}")
    print(f"Canonical SMILES:{canonical_smiles}")
    print(f"Predicted Class: {pred_class}")

    if pred_probs is not None:
        print(f"\nProbability Distribution:")
        for i, class_name in enumerate(class_names):
            if i < len(pred_probs):
                prob = pred_probs[i]
                bar = "█" * int(prob * 20)
                print(f"  {class_name:<10}: {prob:.4f}  {bar}")

    print("-" * 40)


def main():
    print("--- Carcinogenicity Predictor (SMILES Input) ---")
    print("Using RDKit descriptor calculation with Salt Remover.")

    # Construct path
    script_dir = os.path.dirname(os.path.abspath(__file__))
    model_path = os.path.join(script_dir, MODELS_DIR, MODEL_FILE)

    try:
        artifacts = load_model_artifacts(model_path)
        print(f"Model expects {len(artifacts['feature_names'])} features.")
    except Exception as e:
        print(f"\nInitialization Error: {e}")
        return

    print("\nType 'quit' or 'exit' to stop.\n")

    # Interactive Loop
    while True:
        user_input = input("Enter SMILES string: ").strip()

        if user_input.lower() in ['quit', 'exit', 'q']:
            print("Exiting predictor.")
            break

        if not user_input:
            continue

        try:
            predict_from_smiles(user_input, artifacts)
        except Exception as e:
            print(f"[Error] Prediction failed: {e}")


if __name__ == "__main__":
    main()