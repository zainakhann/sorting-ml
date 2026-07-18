"""
House classifier: load data -> split -> compare models -> tune -> evaluate
-> feature importance -> export.
"""

import pandas as pd
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import StandardScaler, LabelEncoder
from constants import TRAITS

# --- Load ---
df = pd.read_csv('synthetic_profiles.csv')
X = df[TRAITS].values

# LabelEncoder needed specifically for XGBoost, which requires numeric
# labels — sklearn's other models would accept strings fine, but keeping
# y numeric everywhere avoids having two code paths.
label_encoder = LabelEncoder()
y = label_encoder.fit_transform(df['house'].values)

# --- Split ---
# stratify=y matters here: a plain random split could accidentally
# under-represent one house in the test set given you only have a
# ~1450-1580 samples per class to begin with.
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

# --- Scale ---
# Fit only on train, then apply to both — fitting on test data would
# leak information about its distribution into "unseen" data.
scaler = StandardScaler()
X_train_s = scaler.fit_transform(X_train)
X_test_s = scaler.transform(X_test)

# Reusable CV splitter for Phases 6-7
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

print(f"Train: {X_train_s.shape}, Test: {X_test_s.shape}")
print(f"House label mapping: {dict(zip(label_encoder.classes_, range(len(label_encoder.classes_))))}")

from sklearn.model_selection import cross_val_score
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from xgboost import XGBClassifier

candidates = {
    'LogisticRegression': LogisticRegression(max_iter=1000),
    'RandomForest': RandomForestClassifier(random_state=42),
    'XGBoost': XGBClassifier(random_state=42, eval_metric='mlogloss'),
}

print("\n=== Model comparison (5-fold CV accuracy on training set) ===")
cv_results = {}
for name, model in candidates.items():
    scores = cross_val_score(model, X_train_s, y_train, cv=cv, scoring='accuracy')
    cv_results[name] = scores
    print(f"{name:20s}  mean={scores.mean():.4f}  std={scores.std():.4f}")

best_name = max(cv_results, key=lambda k: cv_results[k].mean())
print(f"\nBest by CV mean accuracy: {best_name}")

from sklearn.model_selection import GridSearchCV

print(f"\n=== Tuning {best_name} ===")

param_grid = {'C': [0.1, 0.5, 1.0, 3.0, 10.0]}
base_model = LogisticRegression(max_iter=1000)

grid = GridSearchCV(base_model, param_grid, cv=cv, scoring='accuracy', n_jobs=-1)
grid.fit(X_train_s, y_train)

print(f"Best params: {grid.best_params_}")
print(f"Best CV accuracy: {grid.best_score_:.4f}")

best_model = grid.best_estimator_

from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, ConfusionMatrixDisplay
import matplotlib.pyplot as plt

y_pred = best_model.predict(X_test_s)
test_acc = accuracy_score(y_test, y_pred)
print(f"\n=== Held-out test accuracy: {test_acc:.4f} ===")
print(classification_report(y_test, y_pred, target_names=label_encoder.classes_))

house_labels = list(label_encoder.classes_)
cm = confusion_matrix(y_test, y_pred)
fig, ax = plt.subplots(figsize=(5, 5))
ConfusionMatrixDisplay(cm, display_labels=house_labels).plot(ax=ax, cmap='Purples', colorbar=False)
plt.title(f'{best_name} — Confusion Matrix (test set)')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("Saved confusion_matrix.png")

import numpy as np
from constants import TRAITS

plt.figure(figsize=(6, 4))
mean_abs_coef = np.abs(best_model.coef_).mean(axis=0)
order = np.argsort(mean_abs_coef)[::-1]
plt.bar([TRAITS[i] for i in order], mean_abs_coef[order], color='#8b5fbf')
plt.title(f'{best_name} — Mean |Coefficient| Across Classes')
plt.ylabel('Mean |coefficient|')
plt.xticks(rotation=30)
plt.tight_layout()
plt.savefig('feature_importance.png', dpi=150)
plt.close()
print("Saved feature_importance.png")

import json
import joblib

joblib.dump(best_model, 'house_classifier.joblib')
joblib.dump(scaler, 'scaler.joblib')

metadata = {
    'traits_order': TRAITS,
    'house_labels': list(label_encoder.classes_),
    'model_type': best_name,
    'best_params': grid.best_params_,
    'cv_accuracy': round(float(grid.best_score_), 4),
    'test_accuracy': round(float(test_acc), 4),
    'scaler_mean': scaler.mean_.tolist(),
    'scaler_scale': scaler.scale_.tolist(),
}
with open('model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

print("Saved house_classifier.joblib, scaler.joblib, model_metadata.json")

def predict_house(vector: dict) -> dict:
    """
    vector: {'courage': 6, 'curiosity': 2, 'ambition': 1, 'loyalty': 4, 'wisdom': 9, 'empathy': 5}
    returns: {'Gryffindor': 0.05, 'Hufflepuff': 0.02, 'Ravenclaw': 0.87, 'Slytherin': 0.06}
    """
    x = np.array([[vector.get(t, 0) for t in TRAITS]])
    x_s = scaler.transform(x)
    probs = best_model.predict_proba(x_s)[0]
    return dict(zip(label_encoder.classes_, probs.round(4).tolist()))


if __name__ == '__main__':
    test_cases = {
        "Clear Gryffindor (high courage only)":
            {'courage': 9, 'curiosity': 2, 'ambition': 2, 'loyalty': 2, 'wisdom': 1, 'empathy': 2},
        "Clear Hufflepuff (high loyalty + empathy)":
            {'courage': 2, 'curiosity': 2, 'ambition': 1, 'loyalty': 9, 'wisdom': 3, 'empathy': 8},
        "Clear Slytherin (high ambition only)":
            {'courage': 2, 'curiosity': 2, 'ambition': 9, 'loyalty': 1, 'wisdom': 2, 'empathy': 1},
        "Ambiguous: Gryffindor/Slytherin overlap (high courage AND ambition)":
            {'courage': 8, 'curiosity': 2, 'ambition': 8, 'loyalty': 2, 'wisdom': 2, 'empathy': 2},
        "Ambiguous: everything roughly equal":
            {'courage': 5, 'curiosity': 5, 'ambition': 5, 'loyalty': 5, 'wisdom': 5, 'empathy': 5},
    }

    for label, vec in test_cases.items():
        result = predict_house(vec)
        top = max(result, key=result.get)
        print(f"\n{label}")
        print(f"  -> {result}")
        print(f"  top: {top} ({result[top]*100:.1f}%)")