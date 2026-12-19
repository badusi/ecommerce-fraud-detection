"""
Performance Evaluation of KNN and Random Forest Algorithm
for E-commerce Fraud Detection

Complete Implementation with:
- Data Preprocessing (missing values, encoding, scaling)
- SMOTE for Class Imbalance
- Grid Search Hyperparameter Tuning
- 5-Fold Cross-Validation
- Statistical Significance Testing
- Computational Metrics
"""

import pandas as pd
import numpy as np
import time
import joblib
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score, StratifiedKFold
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_auc_score
)
from imblearn.over_sampling import SMOTE
from scipy import stats
import matplotlib.pyplot as plt
import seaborn as sns


# ============================================================
# SECTION 1: DATA ACQUISITION AND PREPARATION
# ============================================================

print("=" * 60)
print("SECTION 1: DATA ACQUISITION AND PREPARATION")
print("=" * 60)

# Load dataset
df = pd.read_csv('data/creditcard.csv')
print(f"\nDataset shape: {df.shape}")
print(f"Dataset columns: {list(df.columns)}")

# Check for missing values
print(f"\nMissing values per column:")
missing = df.isnull().sum()
print(missing[missing > 0] if missing.sum() > 0 else "  No missing values found.")

# Class distribution
print(f"\nOriginal Class Distribution:")
print(f"  Legitimate (0): {df['Class'].value_counts()[0]} ({df['Class'].value_counts()[0]/len(df)*100:.2f}%)")
print(f"  Fraudulent (1): {df['Class'].value_counts()[1]} ({df['Class'].value_counts()[1]/len(df)*100:.4f}%)")


# ============================================================
# SECTION 2: FEATURE ENGINEERING AND PREPROCESSING
# ============================================================

print("\n" + "=" * 60)
print("SECTION 2: FEATURE ENGINEERING AND PREPROCESSING")
print("=" * 60)

# Separate features and target
X = df.drop('Class', axis=1)
y = df['Class']

# Feature Scaling (Standardization)
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)
print("\nFeature scaling applied: StandardScaler (Z-score normalization)")

# Train-Test Split (70:30) with Stratified Sampling
X_train, X_test, y_train, y_test = train_test_split(
    X_scaled, y, test_size=0.3, random_state=42, stratify=y
)
print(f"\nData Splitting (70:30 Stratified):")
print(f"  Training set: {X_train.shape[0]} samples")
print(f"  Test set:     {X_test.shape[0]} samples")


# ============================================================
# SECTION 3: ADDRESSING CLASS IMBALANCE WITH SMOTE
# ============================================================

print("\n" + "=" * 60)
print("SECTION 3: ADDRESSING CLASS IMBALANCE WITH SMOTE")
print("=" * 60)

smote = SMOTE(random_state=42)
X_train_smote, y_train_smote = smote.fit_resample(X_train, y_train)

print(f"\nBefore SMOTE:")
print(f"  Legitimate (0): {np.sum(y_train == 0)}")
print(f"  Fraudulent (1): {np.sum(y_train == 1)}")

print(f"\nAfter SMOTE:")
print(f"  Legitimate (0): {np.sum(y_train_smote == 0)}")
print(f"  Fraudulent (1): {np.sum(y_train_smote == 1)}")
print(f"  Total: {len(y_train_smote)} samples")


# ============================================================
# SECTION 4: HYPERPARAMETER TUNING WITH GRID SEARCH
# ============================================================

print("\n" + "=" * 60)
print("SECTION 4: HYPERPARAMETER TUNING WITH GRID SEARCH")
print("=" * 60)

# --- KNN Grid Search ---
print("\n[4.1] Tuning KNN Hyperparameters...")
knn_params = {
    'n_neighbors': [3, 5, 7, 9, 11, 15],
    'metric': ['euclidean', 'manhattan'],
    'weights': ['uniform', 'distance']
}
knn_grid = GridSearchCV(
    KNeighborsClassifier(),
    knn_params,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=0
)
start = time.time()
knn_grid.fit(X_train_smote, y_train_smote)
knn_grid_time = time.time() - start

print(f"  Best KNN Parameters: {knn_grid.best_params_}")
print(f"  Best KNN F1-Score (CV): {knn_grid.best_score_:.4f}")
print(f"  Grid Search Time: {knn_grid_time:.2f} seconds")

# --- Random Forest Grid Search ---
print("\n[4.2] Tuning Random Forest Hyperparameters...")
rf_params = {
    'n_estimators': [50, 100, 150],
    'max_depth': [10, 15, 20, None],
    'min_samples_split': [2, 5],
    'min_samples_leaf': [1, 2]
}
rf_grid = GridSearchCV(
    RandomForestClassifier(random_state=42),
    rf_params,
    cv=5,
    scoring='f1',
    n_jobs=-1,
    verbose=0
)
start = time.time()
rf_grid.fit(X_train_smote, y_train_smote)
rf_grid_time = time.time() - start

print(f"  Best RF Parameters: {rf_grid.best_params_}")
print(f"  Best RF F1-Score (CV): {rf_grid.best_score_:.4f}")
print(f"  Grid Search Time: {rf_grid_time:.2f} seconds")

# Extract best models
best_knn = knn_grid.best_estimator_
best_rf = rf_grid.best_estimator_


# ============================================================
# SECTION 5: MODEL TRAINING AND PREDICTION
# ============================================================

print("\n" + "=" * 60)
print("SECTION 5: MODEL TRAINING AND PREDICTION")
print("=" * 60)

# Train KNN
print("\n[5.1] Training KNN with best parameters...")
start = time.time()
best_knn.fit(X_train_smote, y_train_smote)
knn_train_time = time.time() - start

start = time.time()
y_pred_knn = best_knn.predict(X_test)
knn_predict_time = time.time() - start

start = time.time()
y_proba_knn = best_knn.predict_proba(X_test)
knn_proba_time = time.time() - start

print(f"  KNN Training Time:  {knn_train_time:.4f} seconds")
print(f"  KNN Prediction Time: {knn_predict_time:.4f} seconds")

# Train Random Forest
print("\n[5.2] Training Random Forest with best parameters...")
start = time.time()
best_rf.fit(X_train_smote, y_train_smote)
rf_train_time = time.time() - start

start = time.time()
y_pred_rf = best_rf.predict(X_test)
rf_predict_time = time.time() - start

start = time.time()
y_proba_rf = best_rf.predict_proba(X_test)
rf_proba_time = time.time() - start

print(f"  RF Training Time:  {rf_train_time:.4f} seconds")
print(f"  RF Prediction Time: {rf_predict_time:.4f} seconds")


# ============================================================
# SECTION 6: EVALUATION METRICS
# ============================================================

print("\n" + "=" * 60)
print("SECTION 6: EVALUATION METRICS")
print("=" * 60)

def evaluate_model(y_true, y_pred, y_proba, model_name):
    """Calculate all evaluation metrics"""
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred)
    rec = recall_score(y_true, y_pred)
    f1 = f1_score(y_true, y_pred)
    auc = roc_auc_score(y_true, y_proba[:, 1])
    cm = confusion_matrix(y_true, y_pred)
    
    print(f"\n{model_name} RESULTS:")
    print("-" * 40)
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print(f"  AUC-ROC:   {auc:.4f}")
    print(f"  Confusion Matrix:")
    print(f"    TN={cm[0][0]}  FP={cm[0][1]}")
    print(f"    FN={cm[1][0]}  TP={cm[1][1]}")
    
    return {
        'accuracy': acc, 'precision': prec, 'recall': rec,
        'f1': f1, 'auc': auc, 'cm': cm
    }

knn_results = evaluate_model(y_test, y_pred_knn, y_proba_knn, "K-NEAREST NEIGHBORS (KNN)")
rf_results = evaluate_model(y_test, y_pred_rf, y_proba_rf, "RANDOM FOREST")


# ============================================================
# SECTION 7: 5-FOLD CROSS-VALIDATION
# ============================================================

print("\n" + "=" * 60)
print("SECTION 7: 5-FOLD CROSS-VALIDATION")
print("=" * 60)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print("\n[7.1] Cross-validating KNN...")
knn_cv_f1 = cross_val_score(best_knn, X_train_smote, y_train_smote, cv=cv, scoring='f1', n_jobs=-1)
knn_cv_acc = cross_val_score(best_knn, X_train_smote, y_train_smote, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"  KNN CV F1-Scores: {[f'{s:.4f}' for s in knn_cv_f1]}")
print(f"  KNN CV Mean F1: {knn_cv_f1.mean():.4f} (+/- {knn_cv_f1.std():.4f})")

print("\n[7.2] Cross-validating Random Forest...")
rf_cv_f1 = cross_val_score(best_rf, X_train_smote, y_train_smote, cv=cv, scoring='f1', n_jobs=-1)
rf_cv_acc = cross_val_score(best_rf, X_train_smote, y_train_smote, cv=cv, scoring='accuracy', n_jobs=-1)
print(f"  RF CV F1-Scores: {[f'{s:.4f}' for s in rf_cv_f1]}")
print(f"  RF CV Mean F1: {rf_cv_f1.mean():.4f} (+/- {rf_cv_f1.std():.4f})")


# ============================================================
# SECTION 8: STATISTICAL SIGNIFICANCE TESTING (PAIRED T-TEST)
# ============================================================

print("\n" + "=" * 60)
print("SECTION 8: STATISTICAL SIGNIFICANCE TESTING")
print("=" * 60)

t_stat, p_value = stats.ttest_rel(knn_cv_f1, rf_cv_f1)
print(f"\nPaired t-test (KNN vs RF F1-Scores across 5 folds):")
print(f"  t-statistic: {t_stat:.4f}")
print(f"  p-value:     {p_value:.4f}")

if p_value < 0.05:
    print(f"  Result: Statistically SIGNIFICANT difference (p < 0.05)")
else:
    print(f"  Result: NO statistically significant difference (p >= 0.05)")


# ============================================================
# SECTION 9: COMPARISON SUMMARY TABLE
# ============================================================

print("\n" + "=" * 60)
print("SECTION 9: COMPARISON SUMMARY")
print("=" * 60)

print(f"\n{'Metric':<20} {'KNN':<15} {'Random Forest':<15} {'Winner':<15}")
print("-" * 65)
print(f"{'Accuracy':<20} {knn_results['accuracy']:<15.4f} {rf_results['accuracy']:<15.4f} {'RF' if rf_results['accuracy'] > knn_results['accuracy'] else 'KNN'}")
print(f"{'Precision':<20} {knn_results['precision']:<15.4f} {rf_results['precision']:<15.4f} {'RF' if rf_results['precision'] > knn_results['precision'] else 'KNN'}")
print(f"{'Recall':<20} {knn_results['recall']:<15.4f} {rf_results['recall']:<15.4f} {'RF' if rf_results['recall'] > knn_results['recall'] else 'KNN'}")
print(f"{'F1-Score':<20} {knn_results['f1']:<15.4f} {rf_results['f1']:<15.4f} {'RF' if rf_results['f1'] > knn_results['f1'] else 'KNN'}")
print(f"{'AUC-ROC':<20} {knn_results['auc']:<15.4f} {rf_results['auc']:<15.4f} {'RF' if rf_results['auc'] > knn_results['auc'] else 'KNN'}")
print(f"{'Train Time (s)':<20} {knn_train_time:<15.4f} {rf_train_time:<15.4f} {'KNN' if knn_train_time < rf_train_time else 'RF'}")
print(f"{'Predict Time (s)':<20} {knn_predict_time:<15.4f} {rf_predict_time:<15.4f} {'KNN' if knn_predict_time < rf_predict_time else 'RF'}")
print(f"{'CV Mean F1':<20} {knn_cv_f1.mean():<15.4f} {rf_cv_f1.mean():<15.4f} {'RF' if rf_cv_f1.mean() > knn_cv_f1.mean() else 'KNN'}")


# ============================================================
# SECTION 10: VISUALIZATION
# ============================================================

print("\n" + "=" * 60)
print("SECTION 10: GENERATING VISUALIZATIONS")
print("=" * 60)

# --- Plot 1: Confusion Matrices ---
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

sns.heatmap(knn_results['cm'], annot=True, fmt='d', cmap='Blues', ax=axes[0],
            xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
axes[0].set_title('KNN Confusion Matrix', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Predicted')
axes[0].set_ylabel('Actual')

sns.heatmap(rf_results['cm'], annot=True, fmt='d', cmap='Greens', ax=axes[1],
            xticklabels=['Legit', 'Fraud'], yticklabels=['Legit', 'Fraud'])
axes[1].set_title('Random Forest Confusion Matrix', fontsize=14, fontweight='bold')
axes[1].set_xlabel('Predicted')
axes[1].set_ylabel('Actual')

plt.tight_layout()
plt.savefig('models/confusion_matrices.png', dpi=150)
plt.show()
print("  Saved: models/confusion_matrices.png")

# --- Plot 2: Performance Metrics Bar Chart ---
metrics = ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC']
knn_scores = [knn_results['accuracy'], knn_results['precision'], knn_results['recall'],
              knn_results['f1'], knn_results['auc']]
rf_scores = [rf_results['accuracy'], rf_results['precision'], rf_results['recall'],
             rf_results['f1'], rf_results['auc']]

x = np.arange(len(metrics))
width = 0.35

fig, ax = plt.subplots(figsize=(12, 6))
bars1 = ax.bar(x - width/2, knn_scores, width, label='KNN', color='#4A90D9')
bars2 = ax.bar(x + width/2, rf_scores, width, label='Random Forest', color='#50B86C')

ax.set_xlabel('Metrics', fontsize=12)
ax.set_ylabel('Score', fontsize=12)
ax.set_title('KNN vs Random Forest Performance Comparison', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(metrics)
ax.legend()
ax.set_ylim(0.7, 1.05)
ax.grid(axis='y', alpha=0.3)

for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2., height + 0.005,
                f'{height:.3f}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('models/performance_comparison.png', dpi=150)
plt.show()
print("  Saved: models/performance_comparison.png")

# --- Plot 3: Cross-Validation Scores ---
fig, ax = plt.subplots(figsize=(10, 5))
folds = [f'Fold {i+1}' for i in range(5)]
x = np.arange(len(folds))
width = 0.35

ax.bar(x - width/2, knn_cv_f1, width, label='KNN', color='#4A90D9')
ax.bar(x + width/2, rf_cv_f1, width, label='Random Forest', color='#50B86C')
ax.set_xlabel('Cross-Validation Folds')
ax.set_ylabel('F1-Score')
ax.set_title('5-Fold Cross-Validation F1-Scores', fontsize=14, fontweight='bold')
ax.set_xticks(x)
ax.set_xticklabels(folds)
ax.legend()
ax.set_ylim(0.7, 1.05)
ax.grid(axis='y', alpha=0.3)

plt.tight_layout()
plt.savefig('models/cross_validation_scores.png', dpi=150)
plt.show()
print("  Saved: models/cross_validation_scores.png")

# --- Plot 4: ROC Curves ---
from sklearn.metrics import roc_curve

fpr_knn, tpr_knn, _ = roc_curve(y_test, y_proba_knn[:, 1])
fpr_rf, tpr_rf, _ = roc_curve(y_test, y_proba_rf[:, 1])

fig, ax = plt.subplots(figsize=(8, 6))
ax.plot(fpr_knn, tpr_knn, label=f'KNN (AUC = {knn_results["auc"]:.4f})', color='#4A90D9', linewidth=2)
ax.plot(fpr_rf, tpr_rf, label=f'Random Forest (AUC = {rf_results["auc"]:.4f})', color='#50B86C', linewidth=2)
ax.plot([0, 1], [0, 1], 'k--', linewidth=1, label='Random Classifier')
ax.set_xlabel('False Positive Rate')
ax.set_ylabel('True Positive Rate')
ax.set_title('ROC Curves Comparison', fontsize=14, fontweight='bold')
ax.legend(loc='lower right')
ax.grid(alpha=0.3)

plt.tight_layout()
plt.savefig('models/roc_curves.png', dpi=150)
plt.show()
print("  Saved: models/roc_curves.png")


# ============================================================
# SECTION 11: SAVE MODELS AND RESULTS
# ============================================================

print("\n" + "=" * 60)
print("SECTION 11: SAVING MODELS AND RESULTS")
print("=" * 60)

joblib.dump(best_knn, 'models/knn_model.pkl')
joblib.dump(best_rf, 'models/random_forest_model.pkl')
joblib.dump(scaler, 'models/scaler.pkl')

# Save results to CSV for report
results_df = pd.DataFrame({
    'Metric': ['Accuracy', 'Precision', 'Recall', 'F1-Score', 'AUC-ROC',
               'Training Time (s)', 'Prediction Time (s)', 'CV Mean F1'],
    'KNN': [knn_results['accuracy'], knn_results['precision'], knn_results['recall'],
            knn_results['f1'], knn_results['auc'],
            knn_train_time, knn_predict_time, knn_cv_f1.mean()],
    'Random Forest': [rf_results['accuracy'], rf_results['precision'], rf_results['recall'],
                      rf_results['f1'], rf_results['auc'],
                      rf_train_time, rf_predict_time, rf_cv_f1.mean()]
})
results_df.to_csv('models/final_results.csv', index=False)

print("\n  ✅ Models saved:")
print("     - models/knn_model.pkl")
print("     - models/random_forest_model.pkl")
print("     - models/scaler.pkl")
print("  ✅ Results saved:")
print("     - models/final_results.csv")
print("  ✅ Plots saved:")
print("     - models/confusion_matrices.png")
print("     - models/performance_comparison.png")
print("     - models/cross_validation_scores.png")
print("     - models/roc_curves.png")

print("\n" + "=" * 60)
print("✅ ANALYSIS COMPLETE")
print("=" * 60)