# Multi-Class Model Selection using ROC and Precision-Recall Curves

## 📋 Project Overview

This assignment focuses on classifying land cover types using satellite image data from the UCI Landsat Satellite dataset. The goal is to perform comprehensive model selection by comparing various classifiers using ROC and Precision-Recall Curve analysis in a multi-class setting with 6 distinct land cover classes.

## 🎯 Problem Statement

Classify land cover types using multi-spectral satellite imagery data and evaluate multiple machine learning models using advanced performance metrics including ROC curves and Precision-Recall analysis.

## 📊 Dataset Information

**Dataset**: Statlog (Landsat Satellite) from UCI Repository (ID: 146)

**Features**:
- 36 spectral band attributes (Integer type, range 0-255)
- Multi-spectral values of pixels in 3x3 neighbourhoods
- Each line contains pixel values from 9 pixels across 4 spectral bands

**Target Classes** (6 land cover types):
- Class 0: red soil (23.82%)
- Class 1: cotton crop (10.92%)
- Class 2: grey soil (21.10%)
- Class 3: damp grey soil (9.73%)
- Class 4: soil with vegetation stubble (10.99%)
- Class 5: very damp grey soil (23.43%)

**Dataset Size**: 6,435 instances

## 🏗️ Project Structure

### Part A: Data Preparation and Baseline

#### 1. Data Loading and Preparation
- Fetch dataset from UCI repository
- Filter out class 6 ("all types present") as per assignment instructions
- Remap labels to continuous range (0-5)
- Analyze class distribution

#### 2. Train/Test Split and Standardization
- 70-30 stratified split
- Feature standardization using StandardScaler

#### 3. Model Training
Six classifiers implemented:
- **K-Nearest Neighbors (KNN)**
- **Decision Tree**
- **Dummy Classifier** (baseline)
- **Logistic Regression**
- **Naive Bayes**
- **Support Vector Classifier (SVC)**

#### 4. Baseline Evaluation
- Accuracy and weighted F1-score comparison
- Performance visualization

### Part B: ROC Analysis for Model Selection

#### 1. Multi-Class ROC Calculation
- **One-vs-Rest (OvR) approach** for multi-class extension
- Macro-averaged and weighted-averaged AUC computation
- Detailed explanation of OvR methodology

#### 2. ROC Curve Visualization
- Macro-averaged ROC curves for all models
- AUC comparison across classifiers
- Random classifier baseline

## 🔧 Technical Implementation

### Key Libraries Used
- `scikit-learn` for machine learning models and metrics
- `matplotlib` and `seaborn` for visualization
- `pandas` and `numpy` for data manipulation
- `ucimlrepo` for dataset access

### Model Evaluation Metrics
- **Accuracy**: Overall classification correctness
- **Weighted F1-Score**: Harmonic mean of precision and recall
- **AUC-ROC**: Area Under Receiver Operating Characteristic curve
- **Macro-Averaged AUC**: Equal weight for all classes
- **Weighted-Averaged AUC**: Class frequency-weighted average

## 📈 Key Results

### Baseline Performance (Accuracy)
- **KNN**: 91.25%
- **SVC**: 89.75%
- **Logistic Regression**: 85.91%
- **Decision Tree**: 83.64%
- **Naive Bayes**: 79.34%
- **Dummy Classifier**: 23.82%

### ROC Analysis (Macro-Averaged AUC)
- **SVC**: 0.9824
- **KNN**: 0.9805
- **Logistic Regression**: 0.9750
- **Naive Bayes**: 0.9543
- **Decision Tree**: 0.8892
- **Dummy Classifier**: 0.5000

## 🎯 Key Findings

1. **SVC and KNN** demonstrate superior performance in both accuracy and AUC metrics
2. **Non-linear classifiers** (SVC, KNN) outperform linear models for this dataset
3. **Decision Tree** shows moderate performance but lower than ensemble methods
4. **Naive Bayes** assumptions may not align well with the feature distributions
5. Clear separation from **random classifier** baseline across all meaningful models

## 🚀 How to Use

1. Install required dependencies:
```bash
pip install ucimlrepo scikit-learn matplotlib seaborn pandas numpy xgboost
