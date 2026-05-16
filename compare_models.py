"""Compare LR / RF / GB with stratified 5-fold CV."""
from __future__ import annotations

import numpy as np
import pandas as pd
import kagglehub

from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import confusion_matrix

from features import prepare

RANDOM_STATE = 42

# ---- load + preprocess ----
DATA_DIR = kagglehub.competition_download("titanic")
train_raw = pd.read_csv(f"{DATA_DIR}/train.csv")
test_raw = pd.read_csv(f"{DATA_DIR}/test.csv")
train, test, _ = prepare(train_raw, test_raw)

DROP = ["PassengerId", "Name", "Ticket", "Cabin", "Survived"]
CATEGORICAL = ["Sex", "Embarked", "Title", "Deck", "AgeBin"]

y = train["Survived"].values
X_train = pd.get_dummies(train.drop(columns=DROP), columns=CATEGORICAL, drop_first=False)
# Align test columns (in case a category is missing in test, e.g. Deck T)
X_test = pd.get_dummies(test.drop(columns=[c for c in DROP if c in test.columns]),
                         columns=CATEGORICAL, drop_first=False)
X_test = X_test.reindex(columns=X_train.columns, fill_value=0)

print(f"X_train shape: {X_train.shape}")
print(f"X_test  shape: {X_test.shape}")
print(f"Features: {list(X_train.columns)}\n")

# ---- models ----
models = {
    "Logistic Regression": Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=RANDOM_STATE)),
    ]),
    "Random Forest": RandomForestClassifier(
        n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1),
    "Gradient Boosting": GradientBoostingClassifier(
        n_estimators=200, random_state=RANDOM_STATE),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)

print("=" * 70)
print(f"{'Model':<22} {'mean acc':>10} {'std':>8} {'min':>8} {'max':>8}")
print("=" * 70)
results = {}
for name, model in models.items():
    scores = cross_val_score(model, X_train, y, cv=cv, scoring="accuracy", n_jobs=-1)
    results[name] = scores
    print(f"{name:<22} {scores.mean():>10.4f} {scores.std():>8.4f} "
          f"{scores.min():>8.4f} {scores.max():>8.4f}")

# ---- confusion matrices via cross_val_predict ----
print("\n" + "=" * 70)
print("AGGREGATED CONFUSION MATRIX (out-of-fold predictions, all 5 folds)")
print("Rows = actual, Cols = predicted")
print("=" * 70)
for name, model in models.items():
    preds = cross_val_predict(model, X_train, y, cv=cv, n_jobs=-1)
    cm = confusion_matrix(y, preds)
    tn, fp, fn, tp = cm.ravel()
    print(f"\n{name}")
    print(f"              pred=0   pred=1")
    print(f"  actual=0   {tn:>6}   {fp:>6}")
    print(f"  actual=1   {fn:>6}   {tp:>6}")
    precision = tp / (tp + fp) if (tp + fp) else 0
    recall = tp / (tp + fn) if (tp + fn) else 0
    f1 = 2 * precision * recall / (precision + recall) if (precision + recall) else 0
    print(f"  Precision (survived)  = {precision:.4f}")
    print(f"  Recall    (survived)  = {recall:.4f}")
    print(f"  F1                    = {f1:.4f}")

# ---- RF feature importances ----
print("\n" + "=" * 70)
print("RANDOM FOREST FEATURE IMPORTANCES (fit on full train)")
print("=" * 70)
rf = RandomForestClassifier(n_estimators=300, random_state=RANDOM_STATE, n_jobs=-1)
rf.fit(X_train, y)
imp = pd.Series(rf.feature_importances_, index=X_train.columns).sort_values(ascending=False)
print(imp.head(20).round(4).to_string())
