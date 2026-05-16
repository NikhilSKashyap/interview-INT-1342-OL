"""Investigate Cabin presence and Age missingness as signals."""
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import kagglehub

DATA_DIR = kagglehub.competition_download("titanic")
train = pd.read_csv(f"{DATA_DIR}/train.csv")

train["HasCabin"] = train["Cabin"].notna().astype(int)
train["AgeMissing"] = train["Age"].isna().astype(int)

print("=" * 60)
print("SURVIVAL BY HASCABIN")
print("=" * 60)
print(train.groupby("HasCabin")["Survived"].agg(["count", "sum", "mean"]).round(4))

print("\n" + "=" * 60)
print("HASCABIN BY PCLASS  (is it just a class proxy?)")
print("=" * 60)
print(train.groupby("Pclass")["HasCabin"].agg(["count", "sum", "mean"]).round(4))

print("\n" + "=" * 60)
print("SURVIVAL BY PCLASS x HASCABIN  (does it carry signal within class?)")
print("=" * 60)
print(train.groupby(["Pclass", "HasCabin"])["Survived"].agg(["count", "mean"]).round(4))

print("\n" + "=" * 60)
print("AGE MISSINGNESS BY PCLASS")
print("=" * 60)
print(train.groupby("Pclass")["AgeMissing"].agg(["count", "sum", "mean"]).round(4))

print("\n" + "=" * 60)
print("AGE MISSINGNESS BY SURVIVAL")
print("=" * 60)
print(train.groupby("Survived")["AgeMissing"].agg(["count", "sum", "mean"]).round(4))

print("\n" + "=" * 60)
print("SURVIVAL BY AGEMISSING (controlling)")
print("=" * 60)
print(train.groupby("AgeMissing")["Survived"].agg(["count", "sum", "mean"]).round(4))

print("\n" + "=" * 60)
print("AGE SUMMARY BY PCLASS")
print("=" * 60)
print(train.groupby("Pclass")["Age"].describe().round(2))

# Plots
fig, axes = plt.subplots(2, 2, figsize=(13, 9))

# 1. Age distribution by survival status
ax = axes[0, 0]
bins = np.arange(0, 85, 5)
ax.hist(train.loc[train["Survived"] == 0, "Age"].dropna(), bins=bins,
        alpha=0.6, label="Died", color="#c0392b")
ax.hist(train.loc[train["Survived"] == 1, "Age"].dropna(), bins=bins,
        alpha=0.6, label="Survived", color="#27ae60")
ax.set_xlabel("Age"); ax.set_ylabel("Count"); ax.set_title("Age distribution by survival")
ax.legend()

# 2. Age distribution by Pclass
ax = axes[0, 1]
for pc, color in zip([1, 2, 3], ["#2980b9", "#f39c12", "#7f8c8d"]):
    ax.hist(train.loc[train["Pclass"] == pc, "Age"].dropna(), bins=bins,
            alpha=0.5, label=f"Pclass {pc}", color=color)
ax.set_xlabel("Age"); ax.set_ylabel("Count"); ax.set_title("Age distribution by Pclass")
ax.legend()

# 3. Survival rate by age bucket
ax = axes[1, 0]
age_buckets = pd.cut(train["Age"], bins=[0, 12, 18, 30, 45, 60, 100],
                    labels=["0-12", "13-18", "19-30", "31-45", "46-60", "60+"])
sr = train.groupby(age_buckets, observed=True)["Survived"].agg(["count", "mean"])
ax.bar(range(len(sr)), sr["mean"], color="#34495e")
ax.set_xticks(range(len(sr)))
ax.set_xticklabels(sr.index, rotation=0)
ax.set_ylabel("Survival rate"); ax.set_title("Survival rate by age bucket")
for i, (n, m) in enumerate(zip(sr["count"], sr["mean"])):
    ax.text(i, m + 0.01, f"n={n}", ha="center", fontsize=8)

# 4. Missing-age rate by Pclass (bar) overlaid with survival of AgeMissing rows
ax = axes[1, 1]
miss_by_class = train.groupby("Pclass")["AgeMissing"].mean()
ax.bar(miss_by_class.index, miss_by_class.values, color="#8e44ad")
ax.set_xticks([1, 2, 3])
ax.set_xlabel("Pclass"); ax.set_ylabel("Fraction with missing Age")
ax.set_title("Age missingness rate by Pclass")
for pc, v in miss_by_class.items():
    ax.text(pc, v + 0.005, f"{v:.1%}", ha="center")

plt.tight_layout()
plt.savefig("/Users/nikhilkashyap/Downloads/interview/interview-test/age_cabin_diagnostics.png", dpi=110)
print("\n→ saved age_cabin_diagnostics.png")
