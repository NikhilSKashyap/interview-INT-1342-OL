"""Feature engineering for the Titanic dataset.

Single source of truth: fit imputation stats on TRAIN only, then transform
both train and test with the same artifacts. Avoids any leakage.
"""
from __future__ import annotations

import re
import pandas as pd

# Map raw titles (after extraction) to canonical buckets
TITLE_MAP = {
    "Mr": "Mr",
    "Mrs": "Mrs",
    "Miss": "Miss",
    "Master": "Master",
    # Synonyms collapse to a primary bucket
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
    # Everything else -> Rare (Dr, Rev, Col, Major, Capt, Sir, Lady,
    # Don, Dona, Jonkheer, the Countess, Countess)
}

AGE_BINS = [0, 12, 18, 35, 55, 200]
AGE_LABELS = ["Child", "Teen", "YoungAdult", "Middle", "Senior"]


def extract_title(name: str) -> str:
    """Pull the title out of a name like 'Braund, Mr. Owen Harris' -> 'Mr'."""
    m = re.search(r",\s*([^.]+)\.", name)
    if not m:
        return "Rare"
    raw = m.group(1).strip()
    return TITLE_MAP.get(raw, "Rare")


def _add_base_features(df: pd.DataFrame) -> pd.DataFrame:
    """Features computable from a single row, no fitted stats needed."""
    df = df.copy()
    df["Title"] = df["Name"].apply(extract_title)
    df["FamilySize"] = df["SibSp"] + df["Parch"] + 1
    df["IsAlone"] = (df["FamilySize"] == 1).astype(int)
    df["HasCabin"] = df["Cabin"].notna().astype(int)
    df["Deck"] = df["Cabin"].str[0].fillna("Unknown")
    df["AgeMissing"] = df["Age"].isna().astype(int)
    return df


def fit_preprocessor(train: pd.DataFrame) -> dict:
    """Compute imputation stats from training data only."""
    t = _add_base_features(train)

    # Age: median by (Title, Pclass), with fallbacks
    age_by_title_pclass = (
        t.groupby(["Title", "Pclass"])["Age"].median().to_dict()
    )
    age_by_title = t.groupby("Title")["Age"].median().to_dict()
    age_global = t["Age"].median()

    # Fare: median by Pclass (test has 1 missing)
    fare_by_pclass = t.groupby("Pclass")["Fare"].median().to_dict()

    # Embarked mode
    embarked_mode = t["Embarked"].mode().iloc[0]

    return {
        "age_by_title_pclass": age_by_title_pclass,
        "age_by_title": age_by_title,
        "age_global": age_global,
        "fare_by_pclass": fare_by_pclass,
        "embarked_mode": embarked_mode,
    }


def transform(df: pd.DataFrame, artifacts: dict) -> pd.DataFrame:
    """Apply fitted preprocessing to any DataFrame (train or test)."""
    df = _add_base_features(df)

    # Impute Embarked
    df["Embarked"] = df["Embarked"].fillna(artifacts["embarked_mode"])

    # Impute Fare by Pclass (test has 1 missing)
    df["Fare"] = df.apply(
        lambda r: artifacts["fare_by_pclass"][r["Pclass"]]
        if pd.isna(r["Fare"]) else r["Fare"],
        axis=1,
    )

    # Impute Age: try (Title, Pclass) -> Title -> global
    def fill_age(row):
        if pd.notna(row["Age"]):
            return row["Age"]
        key = (row["Title"], row["Pclass"])
        if key in artifacts["age_by_title_pclass"] and pd.notna(
            artifacts["age_by_title_pclass"][key]
        ):
            return artifacts["age_by_title_pclass"][key]
        if row["Title"] in artifacts["age_by_title"] and pd.notna(
            artifacts["age_by_title"][row["Title"]]
        ):
            return artifacts["age_by_title"][row["Title"]]
        return artifacts["age_global"]

    df["Age"] = df.apply(fill_age, axis=1)

    # Derived features that require imputed Age/Fare
    df["FarePerPerson"] = df["Fare"] / df["FamilySize"]
    df["AgeBin"] = pd.cut(df["Age"], bins=AGE_BINS, labels=AGE_LABELS,
                          include_lowest=True).astype(str)

    return df


def prepare(train: pd.DataFrame, test: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame, dict]:
    """Convenience: fit on train, transform both."""
    artifacts = fit_preprocessor(train)
    return transform(train, artifacts), transform(test, artifacts), artifacts


if __name__ == "__main__":
    import kagglehub
    DATA_DIR = kagglehub.competition_download("titanic")
    train_raw = pd.read_csv(f"{DATA_DIR}/train.csv")
    test_raw = pd.read_csv(f"{DATA_DIR}/test.csv")

    train, test, artifacts = prepare(train_raw, test_raw)

    print("=" * 60)
    print("FITTED ARTIFACTS")
    print("=" * 60)
    print("Age median by (Title, Pclass):")
    for k, v in sorted(artifacts["age_by_title_pclass"].items()):
        print(f"  {k}: {v:.1f}")
    print(f"Fare median by Pclass: {artifacts['fare_by_pclass']}")
    print(f"Embarked mode: {artifacts['embarked_mode']}")

    print("\n" + "=" * 60)
    print("TRAIN HEAD (engineered columns)")
    print("=" * 60)
    cols = ["Pclass", "Sex", "Age", "Title", "FamilySize", "IsAlone",
            "HasCabin", "Deck", "FarePerPerson", "AgeBin", "Survived"]
    print(train[cols].head(10).to_string())

    print("\n" + "=" * 60)
    print("MISSING AFTER PREP")
    print("=" * 60)
    print("train:", train.isna().sum().loc[lambda s: s > 0].to_dict() or "none")
    print("test: ", test.isna().sum().loc[lambda s: s > 0].to_dict() or "none")

    print("\n" + "=" * 60)
    print("TITLE DISTRIBUTION  (train)")
    print("=" * 60)
    print(train.groupby("Title")["Survived"].agg(["count", "sum", "mean"]).round(4))

    print("\n" + "=" * 60)
    print("SURVIVAL BY FAMILYSIZE")
    print("=" * 60)
    print(train.groupby("FamilySize")["Survived"].agg(["count", "mean"]).round(4))

    print("\n" + "=" * 60)
    print("SURVIVAL BY DECK")
    print("=" * 60)
    print(train.groupby("Deck")["Survived"].agg(["count", "mean"]).round(4))

    print("\n" + "=" * 60)
    print("SURVIVAL BY AGEBIN")
    print("=" * 60)
    print(train.groupby("AgeBin")["Survived"].agg(["count", "mean"]).round(4))
