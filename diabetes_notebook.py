# %%
# \"\"\"
# Diabetes prediction — step-by-step notebook
# Requirements: numpy, pandas, matplotlib, seaborn, scikit-learn, imbalanced-learn, joblib, scipy
# Run: pip install numpy pandas matplotlib seaborn scikit-learn imbalanced-learn joblib scipy
# Save this file as diabetes_notebook.py or paste cells into a Jupyter notebook.
# \"\"\"

# %%
# 0. Imports & configuration
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split, cross_validate, RandomizedSearchCV, GridSearchCV, StratifiedKFold
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score,
                             roc_auc_score, confusion_matrix, classification_report, roc_curve)
from sklearn.calibration import calibration_curve

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier

from imblearn.over_sampling import SMOTE
from imblearn.pipeline import Pipeline as ImbPipeline

import joblib
from scipy.stats import randint

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)

# Make plots prettier
sns.set(style='whitegrid')

# %%
# 1. Load dataset
# Expect a CSV file named 'diabetes.csv' in the current directory with columns:
# Pregnancies, Glucose, BloodPressure, SkinThickness, Insulin, BMI, DiabetesPedigreeFunction, Age, Outcome
DATA_PATH = 'diabetes.csv'
if not os.path.exists(DATA_PATH):
    raise FileNotFoundError(f"Place the PIMA dataset as {DATA_PATH} in the working directory.")
    
df = pd.read_csv("diabetes.csv")
print('Shape:', df.shape)
print(df.head())

# %%
# 2. Initial inspection
print(df.info())
print(df.describe())
print('Duplicate rows:', df.duplicated().sum())
print('Outcome distribution:\\n', df['Outcome'].value_counts())

# %%
# 3. Clean 'zero as missing' for specific features
zero_missing = ['Glucose','BloodPressure','SkinThickness','Insulin','BMI']
df[zero_missing] = df[zero_missing].replace(0, np.nan)
print('Missing counts for columns that use 0 as missing:')
print(df[zero_missing].isnull().sum())

# %%
# 4. EDA — distributions & relationships
plt.figure(figsize=(6,4))
sns.countplot(x='Outcome', data=df)
plt.title('Outcome counts')
plt.show()

# Histograms
_df = df.copy()
_df.hist(figsize=(12,10))
plt.tight_layout()
plt.show()

# Boxplots by outcome for a few features
for col in ['Glucose','BMI','Age','BloodPressure','Insulin','DiabetesPedigreeFunction']:
    if col in df.columns:
        plt.figure(figsize=(6,3))
        sns.boxplot(x='Outcome', y=col, data=df)
        plt.title(f'{col} by Outcome')
        plt.show()

# Correlation
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(), annot=True, fmt='.2f', cmap='coolwarm')
plt.title('Correlation matrix')
plt.show()

# %%
# 5. Feature engineering (optional)
# Example: interaction term and age bins
if 'Age' in df.columns and 'Age_bin' not in df.columns:
    df['Age_bin'] = pd.cut(df['Age'], bins=[20,30,40,50,60,100], labels=False)

if 'Glucose' in df.columns and 'BMI' in df.columns and 'Glucose_BMI' not in df.columns:
    df['Glucose_BMI'] = df['Glucose'] * df['BMI']

print('Added Age_bin and Glucose_BMI (where available)')

# %%
# 6. Prepare features and pipeline components
TARGET = 'Outcome'
X = df.drop(columns=[TARGET])
y = df[TARGET]

# Keep numeric features (including newly created ones)
num_features = X.columns.tolist()
print('Numeric features:', num_features)

# Preprocessing for numeric features: median impute, then StandardScaler
num_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

preprocessor = ColumnTransformer(transformers=[
    ('num', num_transformer, num_features)
])

# %%
# 7. Train/test split (stratified)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE)

print('Train shape:', X_train.shape, 'Test shape:', X_test.shape)
print('Train class dist:\\n', y_train.value_counts(normalize=True))

# %%
# 8. Baseline model: Logistic Regression
pipe_lr = ImbPipeline(steps=[
    ('preprocessor', preprocessor),
    ('smote', SMOTE(random_state=RANDOM_STATE)),  # optional: include to handle imbalance
    ('clf', LogisticRegression(max_iter=1000, random_state=RANDOM_STATE))
])

cv_scoring = ['accuracy','precision','recall','f1','roc_auc']
cv_results = cross_validate(pipe_lr, X_train, y_train, cv=5, scoring=cv_scoring, return_train_score=False)
print('Logistic CV scores:')
for metric in cv_scoring:
    print(f"{metric}: {np.mean(cv_results['test_'+metric]):.3f}")

pipe_lr.fit(X_train, y_train)

# Evaluate on test set
y_pred = pipe_lr.predict(X_test)
y_proba = pipe_lr.predict_proba(X_test)[:,1]
print('\\nTest classification report:')
print(classification_report(y_test, y_pred))
print('ROC AUC:', roc_auc_score(y_test, y_proba))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)
plt.figure(figsize=(4,3))
sns.heatmap(cm, annot=True, fmt='d')
plt.xlabel('Predicted')
plt.ylabel('Actual')
plt.show()

# %%
# 9. Compare multiple models (quick CV)
models = {
    'LogisticRegression': LogisticRegression(max_iter=1000, random_state=RANDOM_STATE),
    'RandomForest': RandomForestClassifier(random_state=RANDOM_STATE),
    'GradientBoosting': GradientBoostingClassifier(random_state=RANDOM_STATE),
    'SVC': SVC(probability=True, random_state=RANDOM_STATE),
    'KNN': KNeighborsClassifier()
}

summary = {}
for name, model in models.items():
    p = ImbPipeline(steps=[('preprocessor', preprocessor), ('smote', SMOTE(random_state=RANDOM_STATE)), ('clf', model)])
    scores = cross_validate(p, X_train, y_train, cv=5, scoring=cv_scoring)
    summary[name] = {m: np.mean(scores['test_'+m]) for m in cv_scoring}

summary_df = pd.DataFrame(summary).T
print(summary_df.sort_values(by='roc_auc', ascending=False))

# %%
# 10. Hyperparameter tuning example for RandomForest (RandomizedSearchCV)
rf_pipe = ImbPipeline(steps=[('preprocessor', preprocessor), ('smote', SMOTE(random_state=RANDOM_STATE)), ('clf', RandomForestClassifier(random_state=RANDOM_STATE))])

param_dist = {
    'clf__n_estimators': randint(100, 500),
    'clf__max_depth': [None, 5, 10, 20, 30],
    'clf__min_samples_split': randint(2, 11),
    'clf__min_samples_leaf': randint(1, 5),
    'clf__criterion': ['gini', 'entropy']
}

rs = RandomizedSearchCV(rf_pipe, param_distributions=param_dist, n_iter=30, scoring='roc_auc', cv=5, random_state=RANDOM_STATE, n_jobs=-1, verbose=1)
rs.fit(X_train, y_train)
print('Best RF params:', rs.best_params_)
print('Best CV ROC AUC:', rs.best_score_)

best_rf = rs.best_estimator_

# Evaluate best on test set
y_pred = best_rf.predict(X_test)
y_proba = best_rf.predict_proba(X_test)[:,1]
print('\\nBest RF Test classification report:')
print(classification_report(y_test, y_pred))
print('Test ROC AUC:', roc_auc_score(y_test, y_proba))

# %%
# 11. Feature importance (from RandomForest)
# Extract feature names after preprocessor: our pipeline uses only numeric columns in same order as num_features
importances = best_rf.named_steps['clf'].feature_importances_
fi = pd.Series(importances, index=num_features).sort_values(ascending=False)
print(fi)
fi.plot(kind='bar', figsize=(8,4))
plt.title('RandomForest feature importances')
plt.show()

# %%
# 12. ROC curve & precision-recall
fpr, tpr, _ = roc_curve(y_test, y_proba)
plt.plot(fpr, tpr, label=f'AUC = {roc_auc_score(y_test,y_proba):.3f}')
plt.plot([0,1],[0,1],'--')
plt.xlabel('FPR'); plt.ylabel('TPR'); plt.title('ROC'); plt.legend(); plt.show()

# %%
# 13. Calibration check (optional) — shows whether probabilities are well calibrated
prob_true, prob_pred = calibration_curve(y_test, y_proba, n_bins=10)
plt.plot(prob_pred, prob_true, marker='o')
plt.plot([0,1],[0,1],'--')
plt.xlabel('Predicted probability')
plt.ylabel('True probability')
plt.title('Calibration curve')
plt.show()

# %%
# 14. Save final model pipeline to disk
joblib.dump(best_rf, 'best_rf_pipeline.joblib')
print('Saved best_rf_pipeline.joblib')

# %%
# 15. Inference helper
def predict_patient(model, patient_dict):
    df_in = pd.DataFrame([patient_dict])
    proba = model.predict_proba(df_in)[:,1][0]
    pred = int(model.predict(df_in)[0])
    return {'prediction': pred, 'probability': float(proba)}

# Example (use real values from your test set)
example = {col: float(X_test.iloc[0][col]) if col in X_test.columns else 0 for col in X_test.columns}
print('Example input:', example)
print('Prediction:', predict_patient(best_rf, example))

# End of notebook
