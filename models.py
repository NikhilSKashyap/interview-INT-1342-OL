"""Compare LogReg / RandomForest / GradientBoosting under 5-fold stratified CV."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, cross_val_score, cross_val_predict
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.metrics import confusion_matrix

from preprocess import fit_stats, transform

SEED = 42
DATA_DIR = "/Users/nikhilkashyap/.cache/kagglehub/competitions/titanic"

# ---------------------------------------------------------------- data
train = pd.read_csv(f"{DATA_DIR}/train.csv")
stats = fit_stats(train)
train_fe = transform(train, stats)

DROP = ["PassengerId", "Name", "Ticket", "Cabin", "Survived"]
CAT = ["Sex", "Title", "Deck", "Embarked", "AgeBin"]

y = train_fe["Survived"].values
X = train_fe.drop(columns=DROP)
X = pd.get_dummies(X, columns=CAT, drop_first=False)

# AgeBin can produce categorical dummies as bool — make numeric for sklearn
X = X.astype(float)

print(f"Feature matrix: {X.shape}  (after one-hot)")
print(f"Class balance: survived={y.mean():.3f}  (n={len(y)})")

# ---------------------------------------------------------------- models
models = {
    "LogisticRegression": Pipeline([
        ("scale", StandardScaler()),
        ("clf", LogisticRegression(max_iter=2000, random_state=SEED)),
    ]),
    "RandomForest": RandomForestClassifier(
        n_estimators=400, random_state=SEED, n_jobs=-1,
    ),
    "GradientBoosting": GradientBoostingClassifier(random_state=SEED),
}

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

print("\n" + "=" * 64)
print("5-FOLD STRATIFIED CV RESULTS")
print("=" * 64)
print(f"{'Model':<22}{'mean acc':>10}{'std':>10}{'min':>10}{'max':>10}")
print("-" * 64)

results = {}
for name, model in models.items():
    scores = cross_val_score(model, X, y, cv=cv, scoring="accuracy", n_jobs=-1)
    results[name] = scores
    print(f"{name:<22}{scores.mean():>10.4f}{scores.std():>10.4f}"
          f"{scores.min():>10.4f}{scores.max():>10.4f}")

# ---------------------------------------------------------------- confusion matrices (aggregated out-of-fold)
print("\n" + "=" * 64)
print("OUT-OF-FOLD CONFUSION MATRICES")
print("=" * 64)
for name, model in models.items():
    preds = cross_val_predict(model, X, y, cv=cv, n_jobs=-1)
    cm = confusion_matrix(y, preds)
    tn, fp, fn, tp = cm.ravel()
    acc = (tp + tn) / cm.sum()
    prec = tp / (tp + fp) if (tp + fp) else 0
    rec = tp / (tp + fn) if (tp + fn) else 0
    print(f"\n{name}")
    print(f"                pred=0   pred=1")
    print(f"  actual=0  {tn:>8}{fp:>9}    (died:     TN={tn}, FP={fp})")
    print(f"  actual=1  {fn:>8}{tp:>9}    (survived: FN={fn}, TP={tp})")
    print(f"  acc={acc:.4f}  precision={prec:.4f}  recall={rec:.4f}")

# ---------------------------------------------------------------- feature importance (RF on full train)
print("\n" + "=" * 64)
print("RANDOM FOREST FEATURE IMPORTANCES (top 20)")
print("=" * 64)
rf = RandomForestClassifier(n_estimators=400, random_state=SEED, n_jobs=-1)
rf.fit(X, y)
imp = pd.Series(rf.feature_importances_, index=X.columns).sort_values(ascending=False)
print(imp.head(20).round(4).to_string())

# Group engineered vs raw to confirm engineered features earned their keep
ENGINEERED_PREFIXES = (
    "Title_", "FamilySize", "IsAlone", "HasCabin", "Deck_",
    "AgeMissing", "FarePerPerson", "AgeBin_",
)
eng_mask = imp.index.to_series().apply(
    lambda c: c.startswith(ENGINEERED_PREFIXES)
)
print(f"\nTotal importance from engineered features: {imp[eng_mask].sum():.4f}")
print(f"Total importance from raw features:        {imp[~eng_mask].sum():.4f}")
