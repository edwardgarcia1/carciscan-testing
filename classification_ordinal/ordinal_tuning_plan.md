# Ordinal Tuning Script Plan

## Overview
Create a new script `ordinal_tuning.py` that performs hyperparameter tuning for `XGBOrdinal` using a **grid-based approach** (not randomized search) with specific predefined configurations.

## Script Location
`classification_ordinal/ordinal_tuning.py`

## Key Features

### 1. Hyperparameter Configurations
The script will test the following 6 configurations (excluding LightGBM and CatBoost as requested):

| Config | Learning Rate | Max Depth | Iterations | Subsample | Column Subsample |
|--------|---------------|-----------|------------|-----------|------------------|
| **Default** | 0.3 | 6 | 100 | 1.0 | 1.0 |
| **Slow Learning** | 0.1 | -1 | 100 | 1.0 | 1.0 |
| **High Regularization** | 0.1 | 6 | 1000 | 1.0 | 1.0 |
| **Shallow Trees** | 0.01 | 6 | 1000 | 0.8 | 0.8 |
| **Deep Trees** | 0.1 | 6 | 300 | 0.5 | 0.5 |
| **XGBoost Light** | 0.05 | 8 | 200 | 0.9 | 0.9 |

### 2. Data Pipeline
- Load dataset from `../dataset/dataset_selective_classes.csv`
- Filter for valid classes: `['Group 1', 'Group 2', 'Group 3']`
- Apply feature selection from `../models/feature_selection/best_feature_subset.pkl`
- Map ordinal targets: `Group 3 -> 0`, `Group 2 -> 1`, `Group 1 -> 2`
- Train/test split: 80/20 with stratification, `random_state=42`

### 3. Model Training
- Use `XGBOrdinal` from the `xgbordinal` package
- Apply balanced sample weights for imbalanced classes
- 5-fold Stratified Cross-Validation
- Optimize for **F1 Macro** score (treats all classes equally)

### 4. Visualization
- Plot average F1 score for each parameter value across all configurations
- Show relationships between:
  - Learning Rate vs F1
  - Max Depth vs F1
  - Iterations vs F1
  - Subsample vs F1
  - Column Subsample vs F1

### 5. Output Files
- `results/ordinal_tuning/cv_results.csv` - Full CV results for all configurations
- `results/ordinal_tuning/param_performance.png` - Parameter vs F1 score plots
- `results/ordinal_tuning/config_comparison.png` - Bar chart comparing all 6 configs
- `models/ordinal_tuning/best_xgbordinal.pkl` - Best model with metadata

## Workflow Diagram

```mermaid
flowchart TD
    A[Load Dataset] --> B[Apply Feature Selection]
    B --> C[Map Ordinal Targets]
    C --> D[Train/Test Split]
    D --> E[Define 6 Configurations]
    E --> F[5-Fold CV for Each Config]
    F --> G[Calculate Avg F1 Score]
    G --> H[Plot Parameter Relationships]
    H --> I[Select Best Config]
    I --> J[Save Results & Model]
```

## Implementation Details

### Parameter Grid Structure
```python
configurations = {
    'Default': {
        'learning_rate': 0.3,
        'max_depth': 6,
        'n_estimators': 100,
        'subsample': 1.0,
        'colsample_bytree': 1.0
    },
    'Slow Learning': {
        'learning_rate': 0.1,
        'max_depth': -1,
        'n_estimators': 100,
        'subsample': 1.0,
        'colsample_bytree': 1.0
    },
    # ... etc
}
```

### Evaluation Metrics
- Primary: **F1 Macro** (for cross-validation scoring)
- Secondary: Accuracy, F1 Weighted, MAE (Ordinal)

### Best Model Selection
- Select configuration with highest mean F1 Macro score from CV
- Retrain on full training set with best parameters
- Evaluate on held-out test set

## Questions for User

1. **Regularization Parameters**: Should I include additional regularization parameters (reg_alpha, reg_lambda, gamma) in the tuning, or keep them at defaults?

2. **Sample Weights**: Should balanced sample weights be applied during training, similar to the classification hyperparameter tuning script?

3. **Additional Configurations**: Would you like me to add any other configurations beyond the 6 specified?

4. **Plot Style**: Should the parameter relationship plots use line charts (like in `classification/hyperparameter_tuning.py`) or bar charts?
