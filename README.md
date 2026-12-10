# Network Intrusion Detection System
> Machine learning pipeline for detecting DDoS attacks using the CICIDS2017 dataset

## Overview

This project builds a binary classifier to distinguish between benign network traffic and DDoS attacks. It covers the full ML pipeline — from raw data exploration to trained, saved models — using the Friday Afternoon DDoS subset of the CICIDS2017 benchmark dataset.

## Dataset

- **Source:** [CICIDS2017](https://www.unb.ca/cic/datasets/ids-2017.html) — Canadian Institute for Cybersecurity
- **File used:** `Friday-WorkingHours-Afternoon-DDos.csv`
- **Size:** ~223,000 samples, 80 features
- **Classes:** BENIGN vs DDoS (binary classification)
- **Class distribution:** ~57% DDoS / ~43% BENIGN

## Project Structure

```
network-intrusion-detection/
├── data/
│   └── Friday-WorkingHours-Afternoon-DDos.csv
├── notebooks/
│   └── eda.ipynb           # Full pipeline: EDA → preprocessing → modeling
├── models/
│   ├── preprocessing_pipeline.pkl
│   ├── logistic_regression.pkl
│   └── random_forest.pkl
└── README.md
```

## Methodology

### 1. Exploratory Data Analysis
- Checked shape, dtypes, missing values, duplicates
- Replaced infinite values with NaN
- Masked invalid negative values
- Visualized class distribution and feature histograms

### 2. Preprocessing
- Stratified 80/20 train/test split
- Custom `SkewnessLogTransformer` — detects and log-transforms skewed features, drops constant features. Sklearn-compatible, no data leakage, pipeline-ready
- Median imputation via `SimpleImputer`
- `StandardScaler` normalization (justified by near-normal distribution post log-transform)

**Why log transformation?** Virtually all features showed extreme right-skewness (skewness values ranging from 19 to 91). After transformation, outlier analysis confirmed approximately normal distributions (mean ≈ median, 0% points beyond 1.5 IQR).

### 3. Models Trained

| Model | Accuracy | F1 Score (macro) |
|---|---|---|
| Logistic Regression | 99.96% | 99.95% |
| Random Forest | 99.99% | 99.99% |

### 4. Evaluation

**Logistic Regression — Confusion Matrix:**
```
                 Predicted
                 BENIGN   DDoS
Actual  BENIGN  [ 19008][   11]
          DDoS  [     9][25595]
```
- 9 missed DDoS attacks (false negatives)
- 11 false alarms (false positives)
- Total error: 20 out of 44,623 samples (0.04%)

**Learning curves** confirmed no overfitting — training and validation scores converge closely across all training sizes.

## Key Design Decisions

- **Custom transformer** ensures no data leakage — fitted only on training data, applied to test
- **Pipeline architecture** makes preprocessing reproducible and deployment-ready
- **StandardScaler over RobustScaler** — chosen after confirming post-transformation normality
- **Stratified split** — preserves class balance in both train and test sets

## Requirements

```
pandas
numpy
scikit-learn
scipy
matplotlib
seaborn
joblib
```

Install with:
```bash
pip install -r requirements.txt
```

## How to Run

```bash
# Clone the repo
git clone https://github.com/yourusername/network-intrusion-detection
cd network-intrusion-detection

# Install dependencies
pip install -r requirements.txt

# Download the dataset from CICIDS2017 and place it in data/

# Run the notebook
jupyter notebook notebooks/eda.ipynb
```

## Loading Saved Models

```python
import joblib

pipeline = joblib.load('models/preprocessing_pipeline.pkl')
rf_clf = joblib.load('models/random_forest.pkl')

# Predict on new data
X_prepared = pipeline.transform(X_new)
predictions = rf_clf.predict(X_prepared)
```

## Results Discussion

The high accuracy (99.96–99.99%) is consistent with published results on the CICIDS2017 Friday DDoS dataset. DDoS traffic produces highly distinctive flow-level features (extreme packet rates, uniform flow sizes) that are linearly separable — even Logistic Regression achieves near-perfect classification. Learning curve analysis confirmed the results reflect genuine generalization, not overfitting.