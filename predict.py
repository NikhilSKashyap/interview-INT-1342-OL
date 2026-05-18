"""Titanic survival prediction — final pipeline.

Trains a GradientBoostingClassifier on engineered features and writes
submission.csv (PassengerId, Survived) for the Kaggle test set.

Approach:
  - Feature engineering (see preprocess.py): Title from Name, FamilySize,
    IsAlone, HasCabin, Deck letter, FarePerPerson, AgeBin, AgeMissing flag.
  - Age imputed by (Title, Pclass) median computed from train only.
  - Fare imputed by Pclass median; Embarked filled with train mode.
  - One-hot encode Sex, Title, Deck, Embarked, AgeBin; test reindexed
    to train columns so unseen categories become zero columns.
  - GradientBoostingClassifier tuned via 5-fold stratified CV grid search
    (24 combos): lr=0.05, max_depth=4, min_samples_leaf=5, n_estimators=100.
    Cross-validated accuracy ~ 0.8395.

Usage:
    python predict.py
        -> writes ./submission.csv
"""
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier

from preprocess import fit_stats, transform

DATA_DIR = "/Users/nikhilkashyap/.cache/kagglehub/competitions/titanic"
SEED = 42

# Drop ID/text columns; the rest are model-ready after preprocess.transform
DROP = ["PassengerId", "Name", "Ticket", "Cabin"]
CAT = ["Sex", "Title", "Deck", "Embarked", "AgeBin"]

# Tuned via 5-fold stratified CV grid search (see tune.py)
BEST_PARAMS = dict(
    learning_rate=0.05,
    max_depth=4,
    min_samples_leaf=5,
    n_estimators=100,
    random_state=SEED,
)


def build_features(df: pd.DataFrame, train_columns=None):
    """One-hot encode and (optionally) align to a reference column set."""
    X = pd.get_dummies(df.drop(columns=DROP, errors="ignore"), columns=CAT, drop_first=False)
    if train_columns is not None:
        # add any missing columns as zero; drop any new ones not seen in train
        X = X.reindex(columns=train_columns, fill_value=0)
    return X.astype(float)


def main():
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")

    # Fit imputation stats on train only (no leakage)
    stats = fit_stats(train)
    train_fe = transform(train, stats)
    test_fe = transform(test, stats)

    y = train_fe["Survived"].values
    X_train = build_features(train_fe.drop(columns=["Survived"]))
    X_test = build_features(test_fe, train_columns=X_train.columns)

    model = GradientBoostingClassifier(**BEST_PARAMS)
    model.fit(X_train, y)
    preds = model.predict(X_test)

    submission = pd.DataFrame({
        "PassengerId": test["PassengerId"],
        "Survived": preds.astype(int),
    })
    out = "submission.csv"
    submission.to_csv(out, index=False)
    print(f"Wrote {out}: {len(submission)} rows  "
          f"(predicted survival rate: {submission['Survived'].mean():.3f})")


if __name__ == "__main__":
    main()
