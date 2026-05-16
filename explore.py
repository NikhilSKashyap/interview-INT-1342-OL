"""Initial data exploration for Titanic survival prediction."""
import pandas as pd
import kagglehub

DATA_DIR = kagglehub.competition_download("titanic")
train = pd.read_csv(f"{DATA_DIR}/train.csv")
test = pd.read_csv(f"{DATA_DIR}/test.csv")

print("=" * 60)
print("SHAPE")
print("=" * 60)
print(f"train: {train.shape}")
print(f"test:  {test.shape}")

print("\n" + "=" * 60)
print("DTYPES")
print("=" * 60)
print(train.dtypes)

print("\n" + "=" * 60)
print("MISSING VALUES (train)")
print("=" * 60)
miss_train = train.isna().sum()
miss_train_pct = (train.isna().mean() * 100).round(2)
print(pd.DataFrame({"missing": miss_train, "pct": miss_train_pct})
      .query("missing > 0")
      .sort_values("missing", ascending=False))

print("\nMISSING VALUES (test)")
miss_test = test.isna().sum()
miss_test_pct = (test.isna().mean() * 100).round(2)
print(pd.DataFrame({"missing": miss_test, "pct": miss_test_pct})
      .query("missing > 0")
      .sort_values("missing", ascending=False))

print("\n" + "=" * 60)
print("OVERALL SURVIVAL RATE")
print("=" * 60)
print(f"{train['Survived'].mean():.4f}  ({train['Survived'].sum()}/{len(train)})")

print("\n" + "=" * 60)
print("SURVIVAL BY SEX")
print("=" * 60)
print(train.groupby("Sex")["Survived"].agg(["count", "sum", "mean"]).round(4))

print("\n" + "=" * 60)
print("SURVIVAL BY PCLASS")
print("=" * 60)
print(train.groupby("Pclass")["Survived"].agg(["count", "sum", "mean"]).round(4))

print("\n" + "=" * 60)
print("SURVIVAL BY EMBARKED")
print("=" * 60)
print(train.groupby("Embarked", dropna=False)["Survived"].agg(["count", "sum", "mean"]).round(4))

print("\n" + "=" * 60)
print("SURVIVAL BY SEX x PCLASS (interaction)")
print("=" * 60)
print(train.groupby(["Sex", "Pclass"])["Survived"].agg(["count", "mean"]).round(4))

print("\n" + "=" * 60)
print("HEAD")
print("=" * 60)
print(train.head())
