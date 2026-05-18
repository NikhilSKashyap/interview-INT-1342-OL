import pandas as pd

DATA_DIR = "/Users/nikhilkashyap/.cache/kagglehub/competitions/titanic"
train = pd.read_csv(f"{DATA_DIR}/train.csv")

print("=" * 60)
print("SHAPE")
print("=" * 60)
print(train.shape)

print("\n" + "=" * 60)
print("DTYPES")
print("=" * 60)
print(train.dtypes)

print("\n" + "=" * 60)
print("MISSING VALUES (count and %)")
print("=" * 60)
miss = pd.DataFrame({
    "n_missing": train.isna().sum(),
    "pct_missing": (train.isna().mean() * 100).round(2),
})
print(miss[miss.n_missing > 0].sort_values("n_missing", ascending=False))

print("\n" + "=" * 60)
print("OVERALL SURVIVAL RATE")
print("=" * 60)
print(f"{train['Survived'].mean():.4f}  (n={len(train)})")

def breakdown(col):
    g = train.groupby(col)["Survived"].agg(["count", "sum", "mean"])
    g.columns = ["n", "survived", "rate"]
    g["rate"] = g["rate"].round(4)
    return g

for col in ["Sex", "Pclass", "Embarked"]:
    print("\n" + "=" * 60)
    print(f"SURVIVAL BY {col.upper()}")
    print("=" * 60)
    print(breakdown(col))

print("\n" + "=" * 60)
print("SURVIVAL BY Sex x Pclass (cross)")
print("=" * 60)
cross = train.groupby(["Sex", "Pclass"])["Survived"].agg(["count", "mean"]).round(4)
print(cross)
