import pandas as pd
from rdkit import Chem
from rdkit.Chem import Descriptors, SaltRemover
from tqdm import tqdm
import sys
import os
import re

# --- Configuration ---
SMILES_PATH = '../dataset/carcinogen_smiles.csv'
OUTPUT_DIR = '../dataset/'
os.makedirs(OUTPUT_DIR, exist_ok=True)


# --- Descriptor Calculation ---

def calculate_rdkit_descriptors(smiles):
    """
    Calculates RDKit descriptors from a canonical, salt-stripped molecule.
    """
    try:
        mol = Chem.MolFromSmiles(smiles)
        if mol is None:
            return False, None, {name: None for name, _ in Descriptors._descList}

        remover = SaltRemover.SaltRemover()
        mol = remover.StripMol(mol, dontRemoveEverything=True)
        if mol.GetNumAtoms() == 0:
            mol = Chem.MolFromSmiles(smiles)

        canonical_smiles = Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)
        mol_canon = Chem.MolFromSmiles(canonical_smiles)
        if mol_canon is None:
            return False, None, {name: None for name, _ in Descriptors._descList}

        descriptors = {name: fn(mol_canon) for name, fn in Descriptors._descList}
        return True, canonical_smiles, descriptors

    except Exception as e:
        print(f"Error for SMILES '{smiles}': {e}", file=sys.stderr)
        return False, None, {name: None for name, _ in Descriptors._descList}


# --- Dynamic Normalization Logic ---

def get_normalizer(no_indication_is_group3=True, merge_2a_2b=False):
    """
    Returns a normalization function configured with specific rules.
    """

    def normalize_carcinogenicity(text):
        if not text or not isinstance(text, str):
            return "No data"

        text_lower = text.strip().lower()

        # --- TIER 1: OVERRIDING PATTERNS ---
        overriding_rules = []

        if no_indication_is_group3:
            overriding_rules.append((r"no indication", "Group 3"))

        overriding_rules.append((r"not listed by iarc", "No data"))

        for pattern, code in overriding_rules:
            if re.search(pattern, text_lower):
                return code

        # --- TIER 2: FIRST-MATCH PATTERNS ---
        first_match_rules = [
            (r"are not classifiable", "Group 3"),
            (r"is not classifiable", "Group 3"),
            (r"\bgroup\s*3\b", "Group 3"),
            (r"^3[\s,:] ", "Group 3"),
        ]

        if merge_2a_2b:
            first_match_rules.extend([
                (r"\bgroup\s*2b\b", "Group 2"),
                (r"2b[\s,:]", "Group 2"),
                (r"\bgroup\s*2a\b", "Group 2"),
                (r"^2a[\s,:]", "Group 2"),
            ])
        else:
            first_match_rules.extend([
                (r"\bgroup\s*2b\b", "Group 2B"),
                (r"2b[\s,:]", "Group 2B"),
                (r"\bgroup\s*2a\b", "Group 2A"),
                (r"^2a[\s,:]", "Group 2A"),
            ])

        first_match_rules.extend([
            (r"\bgroup\s*1\b", "Group 1"),
            (r"^1[\s,:]", "Group 1"),
        ])

        first_match = None
        first_match_pos = len(text_lower) + 1

        for pattern, code in first_match_rules:
            match = re.search(pattern, text_lower)
            if match and match.start() < first_match_pos:
                first_match = (match.start(), code)
                first_match_pos = match.start()

        if first_match:
            return first_match[1]

        return "No data"

    return normalize_carcinogenicity


# --- Dataset Generation Logic ---

def generate_dataset(base_df, config):
    """
    Applies normalization and filtering based on config, then saves the CSV.
    """
    name = config['name']
    normalizer = get_normalizer(
        no_indication_is_group3=config['no_indication_group3'],
        merge_2a_2b=config['merge_2a_2b']
    )

    print(f"\nProcessing '{name}' configuration...")

    df = base_df.copy()
    df['Carcinogenicity'] = df['Carcinogenicity_raw'].apply(normalizer)

    initial_count = len(df)
    df = df[df['Carcinogenicity'] != 'No data']
    final_count = len(df)

    print(f"  - Dropped {initial_count - final_count} rows ('No data').")
    print(f"  - Remaining samples: {final_count}")
    print(f"  - Class distribution:\n{df['Carcinogenicity'].value_counts().to_string()}")

    # descriptor_names = [name for name, _ in Descriptors._descList]
    # cols_to_save = ['CID', 'Carcinogenicity'] + descriptor_names
    # final_df = df[cols_to_save]
    #
    # output_path = os.path.join(OUTPUT_DIR, config['filename'])
    # final_df.to_csv(output_path, index=False)
    # print(f"  - Saved to: {output_path}")


def main():
    print(f"Loading raw data from {SMILES_PATH}...")
    try:
        raw_df = pd.read_csv(SMILES_PATH)
    except FileNotFoundError:
        print(f"Error: File not found at {SMILES_PATH}")
        return

    if 'Compound_CID' in raw_df.columns:
        raw_df.rename(columns={'Compound_CID': 'CID'}, inplace=True)

    raw_df['CID'] = pd.to_numeric(raw_df['CID'], errors='coerce').astype('Int64')

    print("Calculating RDKit descriptors...")
    tqdm.pandas(desc="Calculating Descriptors")

    results = raw_df['SMILES'].progress_apply(calculate_rdkit_descriptors)

    unpacked = pd.DataFrame(results.tolist(), columns=['desc_success', 'canonical_smiles', 'desc_dict'])
    descriptors_df = pd.DataFrame(unpacked['desc_dict'].tolist())

    processed_df = pd.concat([
        raw_df[['CID']],
        raw_df['Carcinogenicity'].rename('Carcinogenicity_raw'),
        descriptors_df
    ], axis=1)

    success_mask = unpacked['desc_success']
    processed_df = processed_df[success_mask].reset_index(drop=True)

    print(f"Descriptor calculation complete. Valid rows: {len(processed_df)}")

    # --- 4 Experiments Configuration ---

    configs = [
        {
            'name': 'More Data',
            'filename': 'dataset_more.csv',
            'no_indication_group3': True,  # Keep "no indication" as Group 3
            'merge_2a_2b': False  # Keep 2A/2B separate
        },
        {
            'name': 'Less Data',
            'filename': 'dataset_less.csv',
            'no_indication_group3': False,  # Drop "no indication"
            'merge_2a_2b': False  # Keep 2A/2B separate
        },
        {
            'name': 'Selective Classes (Merged + More Data)',
            'filename': 'dataset_selective_classes.csv',
            'no_indication_group3': True,  # Keep "no indication" as Group 3
            'merge_2a_2b': True  # Merge 2A/2B -> Group 2
        },
        {
            'name': 'Selective Data (Merged + Less Data)',
            'filename': 'dataset_selective_data.csv',
            'no_indication_group3': False,  # Drop "no indication"
            'merge_2a_2b': True  # Merge 2A/2B -> Group 2
        }
    ]

    for config in configs:
        generate_dataset(processed_df, config)

    print("\n" + "=" * 50)
    print("All datasets generated successfully.")
    print("=" * 50)


if __name__ == "__main__":
    main()