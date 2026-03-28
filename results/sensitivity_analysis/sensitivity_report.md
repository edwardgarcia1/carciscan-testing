# Performance Sensitivity Analysis Report

**Generated:** 2026-03-23 21:24:19

---

## Executive Summary

This report presents a comprehensive sensitivity analysis comparing three machine learning models:

- **XGBOrdinal**: XGBoost-based ordinal classifier
- **LightGBM**: Light Gradient Boosting Machine
- **CatBoost**: Categorical Boosting

The analysis evaluates model performance using weighted metrics across 8 different weight distribution trials.

**Best Performing Model:** XGBOrdinal (Average Total Weighted Score: 0.8596)

---

## Methodology

### Data Preprocessing

- **Dataset:** `dataset_selective_classes.csv`
- **Target Column:** `Carcinogenicity`
- **Valid Classes:** ['Group 1', 'Group 2', 'Group 3']
- **Feature Selection:** Applied from `best_feature_subset.pkl`
- **Validation:** 5-Fold Stratified Cross Validation
- **Sample Weights:** Global balanced class weights applied per fold

### Evaluation Metrics

| Metric | Description |
|--------|-------------|
| **CS (Criterion Score)** | CV-Averaged raw score obtained from model evaluation |
| **CW (Criterion Weight)** | Weight assigned to each criterion (0-1) |
| **WCS (Weighted Criterion Score)** | CS × CW - Adjusted score based on weight |
| **TWS (Total Weighted Score)** | Sum of all WCS values for a trial |

### Weight Distribution Trials

| Trial | Accuracy | Precision | Recall | F1-Score | Description |
|-------|----------|-----------|--------|----------|-------------|
| Trial 1 | 0.25 | 0.25 | 0.25 | 0.25 | Equal Weights |
| Trial 2 | 0.40 | 0.20 | 0.20 | 0.20 | Accuracy-Focused |
| Trial 3 | 0.20 | 0.40 | 0.20 | 0.20 | Precision-Focused |
| Trial 4 | 0.20 | 0.20 | 0.40 | 0.20 | Recall-Focused |
| Trial 5 | 0.20 | 0.20 | 0.20 | 0.40 | F1-Score-Focused |
| Trial 6 | 0.30 | 0.30 | 0.20 | 0.20 | Balanced Emphasis (A+P) |
| Trial 7 | 0.20 | 0.20 | 0.30 | 0.30 | Conservative (R+F1) |
| Trial 8 | 0.30 | 0.20 | 0.30 | 0.20 | Aggressive (A+R) |

---

## Model Performance

### Base Metrics (CV-Averaged, Unweighted)

| Model | Accuracy | Precision | Recall | F1-Score |
|-------|----------|-----------|--------|----------|
| XGBOrdinal | 0.8590 | 0.8609 | 0.8590 | 0.8596 |
| LightGBM | 0.8588 | 0.8564 | 0.8588 | 0.8572 |
| CatBoost | 0.8518 | 0.8549 | 0.8518 | 0.8530 |

---

## Sensitivity Analysis Results

### Trial-by-Trial Results

#### Trial 1: Equal Weights

**Weights:** [0.25, 0.25, 0.25, 0.25]

| Model | Accuracy WCS | Precision WCS | Recall WCS | F1-Score WCS | Total Weighted Score |
|-------|--------------|---------------|------------|--------------|---------------------|
| XGBOrdinal | 0.2147 | 0.2152 | 0.2147 | 0.2149 | 0.8596 |
| LightGBM | 0.2147 | 0.2141 | 0.2147 | 0.2143 | 0.8578 |
| CatBoost | 0.2130 | 0.2137 | 0.2130 | 0.2133 | 0.8529 |

#### Trial 2: Accuracy-Focused

**Weights:** [0.4, 0.2, 0.2, 0.2]

| Model | Accuracy WCS | Precision WCS | Recall WCS | F1-Score WCS | Total Weighted Score |
|-------|--------------|---------------|------------|--------------|---------------------|
| XGBOrdinal | 0.3436 | 0.1722 | 0.1718 | 0.1719 | 0.8595 |
| LightGBM | 0.3435 | 0.1713 | 0.1718 | 0.1714 | 0.8580 |
| CatBoost | 0.3407 | 0.1710 | 0.1704 | 0.1706 | 0.8527 |

#### Trial 3: Precision-Focused

**Weights:** [0.2, 0.4, 0.2, 0.2]

| Model | Accuracy WCS | Precision WCS | Recall WCS | F1-Score WCS | Total Weighted Score |
|-------|--------------|---------------|------------|--------------|---------------------|
| XGBOrdinal | 0.1718 | 0.3443 | 0.1718 | 0.1719 | 0.8599 |
| LightGBM | 0.1718 | 0.3426 | 0.1718 | 0.1714 | 0.8575 |
| CatBoost | 0.1704 | 0.3419 | 0.1704 | 0.1706 | 0.8533 |

#### Trial 4: Recall-Focused

**Weights:** [0.2, 0.2, 0.4, 0.2]

| Model | Accuracy WCS | Precision WCS | Recall WCS | F1-Score WCS | Total Weighted Score |
|-------|--------------|---------------|------------|--------------|---------------------|
| XGBOrdinal | 0.1718 | 0.1722 | 0.3436 | 0.1719 | 0.8595 |
| LightGBM | 0.1718 | 0.1713 | 0.3435 | 0.1714 | 0.8580 |
| CatBoost | 0.1704 | 0.1710 | 0.3407 | 0.1706 | 0.8527 |

#### Trial 5: F1-Score-Focused

**Weights:** [0.2, 0.2, 0.2, 0.4]

| Model | Accuracy WCS | Precision WCS | Recall WCS | F1-Score WCS | Total Weighted Score |
|-------|--------------|---------------|------------|--------------|---------------------|
| XGBOrdinal | 0.1718 | 0.1722 | 0.1718 | 0.3438 | 0.8596 |
| LightGBM | 0.1718 | 0.1713 | 0.1718 | 0.3429 | 0.8577 |
| CatBoost | 0.1704 | 0.1710 | 0.1704 | 0.3412 | 0.8529 |

#### Trial 6: Balanced Emphasis (A+P)

**Weights:** [0.3, 0.3, 0.2, 0.2]

| Model | Accuracy WCS | Precision WCS | Recall WCS | F1-Score WCS | Total Weighted Score |
|-------|--------------|---------------|------------|--------------|---------------------|
| XGBOrdinal | 0.2577 | 0.2583 | 0.1718 | 0.1719 | 0.8597 |
| LightGBM | 0.2576 | 0.2569 | 0.1718 | 0.1714 | 0.8577 |
| CatBoost | 0.2555 | 0.2565 | 0.1704 | 0.1706 | 0.8530 |

#### Trial 7: Conservative (R+F1)

**Weights:** [0.2, 0.2, 0.3, 0.3]

| Model | Accuracy WCS | Precision WCS | Recall WCS | F1-Score WCS | Total Weighted Score |
|-------|--------------|---------------|------------|--------------|---------------------|
| XGBOrdinal | 0.1718 | 0.1722 | 0.2577 | 0.2579 | 0.8595 |
| LightGBM | 0.1718 | 0.1713 | 0.2576 | 0.2572 | 0.8578 |
| CatBoost | 0.1704 | 0.1710 | 0.2555 | 0.2559 | 0.8528 |

#### Trial 8: Aggressive (A+R)

**Weights:** [0.3, 0.2, 0.3, 0.2]

| Model | Accuracy WCS | Precision WCS | Recall WCS | F1-Score WCS | Total Weighted Score |
|-------|--------------|---------------|------------|--------------|---------------------|
| XGBOrdinal | 0.2577 | 0.1722 | 0.2577 | 0.1719 | 0.8595 |
| LightGBM | 0.2576 | 0.1713 | 0.2576 | 0.1714 | 0.8580 |
| CatBoost | 0.2555 | 0.1710 | 0.2555 | 0.1706 | 0.8527 |

---

## Model Summary (Average Across All Trials)

| Model | Avg Accuracy WCS | Avg Precision WCS | Avg Recall WCS | Avg F1-Score WCS | Avg Total Weighted Score |
|-------|------------------|-------------------|----------------|------------------|-------------------------|
| XGBOrdinal | 0.2201 | 0.2098 | 0.2201 | 0.2095 | 0.8596 |
| LightGBM | 0.2201 | 0.2087 | 0.2201 | 0.2089 | 0.8578 |
| CatBoost | 0.2183 | 0.2084 | 0.2183 | 0.2079 | 0.8529 |

---

## Visualizations

### 1. Trial Comparison Bar Chart

WCS values across all trials for each model and criterion.

![Trial Comparison Bar Chart](visualizations/trial_comparison_bar.png)

### 2. Model Performance Radar Chart

Performance profiles for each model across all criteria.

![Model Radar Chart](visualizations/model_radar_chart.png)

### 3. WCS Heatmap

Heatmap showing Total Weighted Score and Average WCS values.

![WCS Heatmap](visualizations/wcs_heatmap.png)

### 4. Average WCS Bar Chart

Average WCS by model and criterion.

![Average WCS Bar Chart](visualizations/avg_wcs_bar_chart.png)

### 5. Total Weighted Score Comparison

Comparison of average total weighted scores across models.

![TWS Comparison Chart](visualizations/tws_comparison_chart.png)

---

## Conclusion

### Trial Rankings

| Trial | 1st Place | 2nd Place | 3rd Place |
|-------|-----------|-----------|-----------|
| Trial 1 | XGBOrdinal (0.8596) | LightGBM (0.8578) | CatBoost (0.8529) |
| Trial 2 | XGBOrdinal (0.8595) | LightGBM (0.8580) | CatBoost (0.8527) |
| Trial 3 | XGBOrdinal (0.8599) | LightGBM (0.8575) | CatBoost (0.8533) |
| Trial 4 | XGBOrdinal (0.8595) | LightGBM (0.8580) | CatBoost (0.8527) |
| Trial 5 | XGBOrdinal (0.8596) | LightGBM (0.8577) | CatBoost (0.8529) |
| Trial 6 | XGBOrdinal (0.8597) | LightGBM (0.8577) | CatBoost (0.8530) |
| Trial 7 | XGBOrdinal (0.8595) | LightGBM (0.8578) | CatBoost (0.8528) |
| Trial 8 | XGBOrdinal (0.8595) | LightGBM (0.8580) | CatBoost (0.8527) |

### Win Count by Model

| Model | Wins |
|-------|------|
| XGBOrdinal | 8 |
| LightGBM | 0 |
| CatBoost | 0 |

**Overall Winner:** XGBOrdinal with 8 wins

---

*This report was automatically generated by the sensitivity analysis script.*