"""Feature engineering for the Titanic dataset.

Usage:
    stats = fit_stats(train_df)
    train_fe = transform(train_df, stats)
    test_fe  = transform(test_df,  stats)
"""
import re
import numpy as np
import pandas as pd

TITLE_RE = re.compile(r",\s*([^\.]+)\.")

# Common synonym collapses
TITLE_MAP = {
    "Mlle": "Miss",
    "Ms": "Miss",
    "Mme": "Mrs",
}
KEEP_TITLES = {"Mr", "Mrs", "Miss", "Master"}

AGE_BINS = [0, 12, 18, 35, 55, np.inf]
AGE_LABELS = ["Child", "Teen", "YoungAdult", "Middle", "Senior"]


def _extract_title(name: str) -> str:
    m = TITLE_RE.search(name)
    if not m:
        return "Rare"
    t = m.group(1).strip()
    t = TITLE_MAP.get(t, t)
    return t if t in KEEP_TITLES else "Rare"


def fit_stats(train: pd.DataFrame) -> dict:
    """Compute imputation statistics from training data only."""
    df = train.copy()
    df["Title"] = df["Name"].map(_extract_title)

    title_pclass_age = (
        df.groupby(["Title", "Pclass"])["Age"].median()
    )
    return {
        "title_pclass_age": title_pclass_age,
        "global_age_median": df["Age"].median(),
        "pclass_fare_median": df.groupby("Pclass")["Fare"].median(),
        "global_fare_median": df["Fare"].median(),
        "embarked_mode": df["Embarked"].mode().iloc[0],
    }


def transform(df: pd.DataFrame, stats: dict) -> pd.DataFrame:
    """Apply feature engineering using pre-fit stats. Returns a new DataFrame."""
    out = df.copy()

    # --- Title ---
    out["Title"] = out["Name"].map(_extract_title)

    # --- Family features ---
    out["FamilySize"] = out["SibSp"] + out["Parch"] + 1
    out["IsAlone"] = (out["FamilySize"] == 1).astype(int)

    # --- Cabin features ---
    out["HasCabin"] = out["Cabin"].notna().astype(int)
    out["Deck"] = out["Cabin"].astype(str).str[0].where(out["Cabin"].notna(), "Unknown")

    # --- Missingness flag BEFORE imputing Age ---
    out["AgeMissing"] = out["Age"].isna().astype(int)

    # --- Age imputation: median by (Title, Pclass), fallback to global ---
    tp_age = stats["title_pclass_age"]
    def _impute_age(row):
        if pd.notna(row["Age"]):
            return row["Age"]
        key = (row["Title"], row["Pclass"])
        if key in tp_age.index and pd.notna(tp_age.loc[key]):
            return tp_age.loc[key]
        return stats["global_age_median"]
    out["Age"] = out.apply(_impute_age, axis=1)

    # --- Fare: test set has 1 missing; fill by Pclass median from train ---
    if out["Fare"].isna().any():
        pc_fare = stats["pclass_fare_median"]
        out["Fare"] = out.apply(
            lambda r: r["Fare"] if pd.notna(r["Fare"])
            else pc_fare.get(r["Pclass"], stats["global_fare_median"]),
            axis=1,
        )

    # --- Fare per person ---
    out["FarePerPerson"] = out["Fare"] / out["FamilySize"]

    # --- Embarked: fill with train mode ---
    out["Embarked"] = out["Embarked"].fillna(stats["embarked_mode"])

    # --- Age bins (after imputation) ---
    out["AgeBin"] = pd.cut(out["Age"], bins=AGE_BINS, labels=AGE_LABELS, right=False)

    return out


if __name__ == "__main__":
    DATA_DIR = "/Users/nikhilkashyap/.cache/kagglehub/competitions/titanic"
    train = pd.read_csv(f"{DATA_DIR}/train.csv")
    test = pd.read_csv(f"{DATA_DIR}/test.csv")

    stats = fit_stats(train)
    train_fe = transform(train, stats)
    test_fe = transform(test, stats)

    print("Train shape:", train_fe.shape, "  Test shape:", test_fe.shape)
    print("\nNew columns:", [c for c in train_fe.columns if c not in train.columns])

    print("\n--- Title distribution (train) ---")
    print(train_fe["Title"].value_counts())

    print("\n--- Survival rate by Title ---")
    print(train_fe.groupby("Title")["Survived"].agg(["count", "mean"]).round(4))

    print("\n--- Survival rate by FamilySize ---")
    print(train_fe.groupby("FamilySize")["Survived"].agg(["count", "mean"]).round(4))

    print("\n--- Survival rate by IsAlone ---")
    print(train_fe.groupby("IsAlone")["Survived"].agg(["count", "mean"]).round(4))

    print("\n--- Survival rate by Deck ---")
    print(train_fe.groupby("Deck")["Survived"].agg(["count", "mean"]).round(4))

    print("\n--- Survival rate by AgeBin ---")
    print(train_fe.groupby("AgeBin", observed=True)["Survived"].agg(["count", "mean"]).round(4))

    # Sanity: no NaNs in engineered columns
    engineered = ["Title", "FamilySize", "IsAlone", "HasCabin", "Deck",
                  "AgeMissing", "Age", "Fare", "FarePerPerson", "AgeBin", "Embarked"]
    print("\n--- NaN check on engineered features ---")
    print("Train:", train_fe[engineered].isna().sum().to_dict())
    print("Test :", test_fe[engineered].isna().sum().to_dict())

    # Show the (Title, Pclass) age medians used for imputation
    print("\n--- Age imputation table (Title x Pclass) ---")
    print(stats["title_pclass_age"].unstack().round(1))
