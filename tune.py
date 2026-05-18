"""Grid-search GradientBoosting, then dissect its OOF errors."""
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold, GridSearchCV, cross_val_predict
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import classification_report, confusion_matrix

from preprocess import fit_stats, transform

SEED = 42
DATA_DIR = "/Users/nikhilkashyap/.cache/kagglehub/competitions/titanic"

# -------------------------------------------------------------- data
train = pd.read_csv(f"{DATA_DIR}/train.csv")
stats = fit_stats(train)
train_fe = transform(train, stats)

DROP = ["PassengerId", "Name", "Ticket", "Cabin", "Survived"]
CAT = ["Sex", "Title", "Deck", "Embarked", "AgeBin"]

y = train_fe["Survived"].values
X = pd.get_dummies(train_fe.drop(columns=DROP), columns=CAT, drop_first=False).astype(float)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# -------------------------------------------------------------- grid search
param_grid = {
    "max_depth": [3, 4, 5],
    "learning_rate": [0.05, 0.1],
    "n_estimators": [100, 200],
    "min_samples_leaf": [1, 5],
}
n_combos = np.prod([len(v) for v in param_grid.values()])
print(f"Grid: {n_combos} combinations x 5 folds = {n_combos*5} fits\n")

gs = GridSearchCV(
    GradientBoostingClassifier(random_state=SEED),
    param_grid=param_grid,
    cv=cv,
    scoring="accuracy",
    n_jobs=-1,
    refit=True,
)
gs.fit(X, y)

print("=" * 64)
print("GRID SEARCH RESULTS")
print("=" * 64)
print("Best params:", gs.best_params_)
print(f"Best CV accuracy: {gs.best_score_:.4f}")

# top-5 combos
res = pd.DataFrame(gs.cv_results_)
top = (
    res[["params", "mean_test_score", "std_test_score"]]
    .sort_values("mean_test_score", ascending=False)
    .head(5)
    .reset_index(drop=True)
)
print("\nTop 5 combos:")
for i, row in top.iterrows():
    print(f"  {row['mean_test_score']:.4f} (+/- {row['std_test_score']:.4f})  {row['params']}")

best = gs.best_estimator_

# -------------------------------------------------------------- OOF metrics
print("\n" + "=" * 64)
print("OUT-OF-FOLD CLASSIFICATION REPORT (best model)")
print("=" * 64)
oof_pred = cross_val_predict(best, X, y, cv=cv, n_jobs=-1)
print(classification_report(y, oof_pred, target_names=["Died (0)", "Survived (1)"], digits=4))
cm = confusion_matrix(y, oof_pred)
tn, fp, fn, tp = cm.ravel()
print(f"Confusion matrix:")
print(f"                pred=0   pred=1")
print(f"  actual=0  {tn:>8}{fp:>9}")
print(f"  actual=1  {fn:>8}{tp:>9}")
print(f"  FN (missed survivors): {fn}   FP (false alarms): {fp}")

# -------------------------------------------------------------- error patterns
print("\n" + "=" * 64)
print("ERROR ANALYSIS — who is the model getting wrong?")
print("=" * 64)

err_df = train_fe.copy()
err_df["pred"] = oof_pred
err_df["error_type"] = np.where(
    err_df["Survived"] == err_df["pred"], "correct",
    np.where(err_df["Survived"] == 1, "FN", "FP"),
)

def segment(col, df=err_df):
    out = (
        df.groupby([col, "error_type"]).size().unstack(fill_value=0)
    )
    for c in ["correct", "FN", "FP"]:
        if c not in out.columns:
            out[c] = 0
    out["total"] = out.sum(axis=1)
    out["FN_rate"] = (out["FN"] / out["total"]).round(3)
    out["FP_rate"] = (out["FP"] / out["total"]).round(3)
    return out[["total", "correct", "FN", "FP", "FN_rate", "FP_rate"]]

for col in ["Sex", "Pclass", "Title", "IsAlone"]:
    print(f"\n--- by {col} ---")
    print(segment(col))

# Sex x Pclass joint view (where the most interesting errors live)
print("\n--- by Sex x Pclass ---")
joint = err_df.groupby(["Sex", "Pclass", "error_type"]).size().unstack(fill_value=0)
for c in ["correct", "FN", "FP"]:
    if c not in joint.columns:
        joint[c] = 0
joint["total"] = joint.sum(axis=1)
joint["FN_rate"] = (joint["FN"] / joint["total"]).round(3)
joint["FP_rate"] = (joint["FP"] / joint["total"]).round(3)
print(joint[["total", "correct", "FN", "FP", "FN_rate", "FP_rate"]])

# Fare bands for context
err_df["FareBand"] = pd.qcut(err_df["Fare"], q=4, labels=["Q1", "Q2", "Q3", "Q4"])
print("\n--- by FareBand (quartile) ---")
print(segment("FareBand"))

# Sample of the actual mistakes — what do they look like?
print("\n--- 10 random FN (model said 'died', they survived) ---")
fn_rows = err_df[err_df["error_type"] == "FN"][
    ["Sex", "Pclass", "Age", "Title", "FamilySize", "Fare", "HasCabin", "Embarked"]
].sample(min(10, (err_df["error_type"] == "FN").sum()), random_state=SEED)
print(fn_rows.to_string())

print("\n--- 10 random FP (model said 'survived', they died) ---")
fp_rows = err_df[err_df["error_type"] == "FP"][
    ["Sex", "Pclass", "Age", "Title", "FamilySize", "Fare", "HasCabin", "Embarked"]
].sample(min(10, (err_df["error_type"] == "FP").sum()), random_state=SEED)
print(fp_rows.to_string())
