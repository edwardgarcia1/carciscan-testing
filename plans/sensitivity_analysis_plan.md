# Performance Sensitivity Analysis Plan

## Overview

This document outlines the plan for conducting a performance sensitivity analysis comparing **XGBOrdinal**, **LightGBM**, and **CatBoost** models. The analysis will evaluate models using weighted accuracy, precision, recall, and f1-score across 8 different weight distribution trials.

## Objectives

1. Train XGBOrdinal, LightGBM, and CatBoost models using the same approach as `final_training.py`
2. Evaluate models using weighted metrics (accuracy, precision, recall, f1-score)
3. Perform sensitivity analysis with 8 different weight distributions
4. Generate comprehensive markdown report with tables and visualizations

## System Architecture

```mermaid
flowchart TD
    A[Load Dataset] --> B[Apply Feature Selection]
    B --> C[Prepare Target with Ordinal Mapping]
    C --> D[Compute Sample Weights]
    
    D --> E[Train XGBOrdinal Model]
    D --> F[Train LightGBM Model]
    D --> G[Train CatBoost Model]
    
    E --> H[Evaluate Models]
    F --> H
    G --> H
    
    H --> I[Calculate Metrics: Accuracy, Precision, Recall, F1]
    I --> J[Apply 8 Weight Distributions]
    
    J --> K[Calculate CS, CW, WCS for Each Trial]
    K --> L[Generate Visualizations]
    L --> M[Create Markdown Report]
```

## Data Flow Diagram

```mermaid
sequenceDiagram
    participant User
    participant Script
    participant Dataset
    participant Models
    participant Evaluator
    participant Report
    
    User->>Script: Request Sensitivity Analysis
    Script->>Dataset: Load dataset_selective_classes.csv
    Dataset-->>Script: Return DataFrame
    Script->>Dataset: Apply Feature Selection
    Script->>Models: Train XGBOrdinal
    Script->>Models: Train LightGBM
    Script->>Models: Train CatBoost
    Models-->>Script: Return Trained Models
    Script->>Evaluator: Evaluate Models
    Evaluator-->>Script: Return Metrics
    Script->>Evaluator: Apply Weight Distributions
    Evaluator-->>Script: Return WCS Values
    Script->>Report: Generate Markdown Report
    Report-->>User: Return Analysis Report
```

## Weight Distribution Trials

The analysis will use 8 pre-defined weight distributions across 4 criteria (Accuracy, Precision, Recall, F1-Score):

| Trial | Accuracy | Precision | Recall | F1-Score | Description |
|-------|----------|-----------|--------|----------|-------------|
| 1 | 0.25 | 0.25 | 0.25 | 0.25 | Equal weights (baseline) |
| 2 | 0.40 | 0.20 | 0.20 | 0.20 | Accuracy-focused |
| 3 | 0.20 | 0.40 | 0.20 | 0.20 | Precision-focused |
| 4 | 0.20 | 0.20 | 0.40 | 0.20 | Recall-focused |
| 5 | 0.20 | 0.20 | 0.20 | 0.40 | F1-Score-focused |
| 6 | 0.30 | 0.30 | 0.20 | 0.20 | Balanced with emphasis on A/P |
| 7 | 0.20 | 0.20 | 0.30 | 0.30 | Conservative (R+F1 emphasis) |
| 8 | 0.30 | 0.20 | 0.30 | 0.20 | Aggressive (A+R emphasis) |

## Evaluation Metrics

### Criterion Score (CS)
The raw score obtained from model evaluation for each criterion:
- **Accuracy**: Weighted accuracy score
- **Precision**: Weighted precision score
- **Recall**: Weighted recall score
- **F1-Score**: Weighted f1-score

### Criterion Weight (CW)
The weight assigned to each criterion (0-1, summing to 1 across all criteria)

### Weighted Criterion Score (WCS)
The adjusted score based on the criterion weight:
```
WCS = CS × CW
```

### Total Weighted Score (TWS)
The sum of all WCS values for a model in a given trial:
```
TWS = Σ(WCS) for all criteria
```

## Output Structure

```
results/sensitivity_analysis/
├── sensitivity_report.md          # Main markdown report
├── trial_results.csv              # Raw trial data
├── model_comparison.csv           # Model comparison summary
├── visualizations/
│   ├── trial_comparison_bar.png   # Bar chart across trials
│   ├── model_radar_chart.png      # Radar chart for each model
│   └── wcs_heatmap.png            # Heatmap of WCS values
```

## Implementation Steps

### Step 1: Setup and Configuration
- Create output directories
- Define configuration constants
- Import required libraries

### Step 2: Data Loading and Preprocessing
- Load dataset from `../dataset/dataset_selective_classes.csv`
- Apply feature selection from `../models/feature_selection/best_feature_subset.pkl`
- Map target labels to ordinal values
- Compute sample weights using balanced class weights

### Step 3: Model Training
- Train XGBOrdinal using best hyperparameters from `../models/hyperparameter_tuning/tuned_xgbordinal.pkl`
- Train LightGBM with comparable hyperparameters
- Train CatBoost with comparable hyperparameters
- All models trained on full dataset with sample weights

### Step 4: Model Evaluation
- Generate predictions on held-out test set (80/20 split)
- Calculate weighted accuracy, precision, recall, and f1-score
- Store metrics for each model

### Step 5: Sensitivity Analysis
- Apply 8 weight distributions
- Calculate CS, CW, and WCS for each trial
- Compute Total Weighted Score for ranking

### Step 6: Visualization Generation
- Bar chart: Model performance comparison across trials
- Radar chart: Performance profiles for each model
- Heatmap: WCS values matrix

### Step 7: Report Generation
- Create comprehensive markdown report
- Include all tables, charts, and analysis
- Save to `results/sensitivity_analysis/sensitivity_report.md`

## File Structure

```
carciscan-testing/
├── classification/
│   ├── final_training.py          # Reference training approach
│   └── sensitivity_analysis.py    # New analysis script
├── models/
│   ├── feature_selection/
│   │   └── best_feature_subset.pkl
│   ├── hyperparameter_tuning/
│   │   └── tuned_xgbordinal.pkl
│   └── final_model/
│       └── final_xgbordinal_model.pkl
├── results/
│   └── sensitivity_analysis/
│       ├── sensitivity_report.md
│       ├── trial_results.csv
│       ├── model_comparison.csv
│       └── visualizations/
└── dataset/
    └── dataset_selective_classes.csv
```

## Dependencies

- pandas
- numpy
- scikit-learn
- xgboost
- xgbordinal
- lightgbm
- catboost
- matplotlib
- seaborn

## Success Criteria

1. All three models (XGBOrdinal, LightGBM, CatBoost) are trained successfully
2. Evaluation metrics are calculated correctly for all models
3. All 8 weight distribution trials are completed
4. Visualizations are generated and saved
5. Comprehensive markdown report is created with all findings

## Next Steps

Once this plan is approved, I will switch to **Code** mode to implement the sensitivity analysis script.
