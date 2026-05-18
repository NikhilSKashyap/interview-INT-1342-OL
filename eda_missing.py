import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

DATA_DIR = "/Users/nikhilkashyap/.cache/kagglehub/competitions/titanic"
train = pd.read_csv(f"{DATA_DIR}/train.csv")

train["HasCabin"] = train["Cabin"].notna().astype(int)

print("=" * 64)
print("CABIN PRESENCE vs SURVIVAL")
print("=" * 64)
g = train.groupby("HasCabin")["Survived"].agg(["count", "sum", "mean"]).round(4)
g.columns = ["n", "survived", "rate"]
print(g)

print("\nSurvival rate by HasCabin x Pclass (does it survive controlling for class?)")
cross = train.groupby(["Pclass", "HasCabin"])["Survived"].agg(["count", "mean"]).round(4)
print(cross)

print("\nHasCabin rate by Pclass (how confounded is it with class?)")
print(train.groupby("Pclass")["HasCabin"].mean().round(4))

print("\n" + "=" * 64)
print("AGE MISSINGNESS")
print("=" * 64)
train["AgeMissing"] = train["Age"].isna().astype(int)

print("Age-missing rate by Pclass:")
print(train.groupby("Pclass")["AgeMissing"].agg(["count", "sum", "mean"]).round(4))

print("\nAge-missing rate by Survived:")
print(train.groupby("Survived")["AgeMissing"].agg(["count", "sum", "mean"]).round(4))

print("\nAge-missing rate by Sex:")
print(train.groupby("Sex")["AgeMissing"].agg(["count", "sum", "mean"]).round(4))

print("\nSurvival rate for AgeMissing vs not:")
print(train.groupby("AgeMissing")["Survived"].agg(["count", "mean"]).round(4))

print("\n" + "=" * 64)
print("AGE DISTRIBUTION — quantiles by group")
print("=" * 64)
qs = [0.1, 0.25, 0.5, 0.75, 0.9]
print("\nBy Survived:")
print(train.groupby("Survived")["Age"].describe(percentiles=qs).round(2))
print("\nBy Pclass:")
print(train.groupby("Pclass")["Age"].describe(percentiles=qs).round(2))

# ---- Plots ----
fig, axes = plt.subplots(1, 2, figsize=(13, 5))

# Age by survival
bins = np.arange(0, 81, 4)
for s, label, color in [(0, "Died", "#c44"), (1, "Survived", "#4a4")]:
    axes[0].hist(
        train.loc[train.Survived == s, "Age"].dropna(),
        bins=bins, alpha=0.55, label=label, color=color, edgecolor="white",
    )
axes[0].set_title("Age distribution by survival")
axes[0].set_xlabel("Age"); axes[0].set_ylabel("count"); axes[0].legend()

# Age by Pclass
colors = {1: "#1f77b4", 2: "#ff7f0e", 3: "#2ca02c"}
for pc in [1, 2, 3]:
    axes[1].hist(
        train.loc[train.Pclass == pc, "Age"].dropna(),
        bins=bins, alpha=0.5, label=f"Pclass {pc}", color=colors[pc], edgecolor="white",
    )
axes[1].set_title("Age distribution by Pclass")
axes[1].set_xlabel("Age"); axes[1].set_ylabel("count"); axes[1].legend()

plt.tight_layout()
out = "/Users/nikhilkashyap/Downloads/interview/interview-test/age_distributions.png"
plt.savefig(out, dpi=110)
print(f"\nSaved plot: {out}")
