# Titanic Survival — Analysis

## TL;DR

Gradient-boosted trees on hand-engineered features reach **~84% cross-validated accuracy** (5-fold stratified, std 0.02). The result is honest but not state-of-the-art: model selection and tuning bought us very little — we're feature-limited, not model-limited. The remaining 16% error is structural, concentrated in two passenger profiles where the model can't separate winners from losers with the available signal.

## EDA — who survived

Three findings drove the rest of the work.

1. **Sex is the dominant feature.** Female survival 74.2% vs male 18.9% (raw). Every model recovers this first.
2. **Class matters monotonically** — 1st: 63.0%, 2nd: 47.3%, 3rd: 24.2% — but interacts non-linearly with Sex:
   - Female 1st/2nd class: 96.8% / 92.1% (nearly everyone)
   - Female 3rd class: 50.0% (sharp cliff)
   - Male 1st class: 36.9% vs male 2nd/3rd: ~14%
   That non-linearity is why tree-based models beat plain logistic regression here.
3. **Missingness is itself signal.** `Cabin` is missing for 77% of passengers; the 23% with a recorded cabin survived at 66.7% vs 30.0% for those without. Within every Pclass, having a cabin recorded raises survival rate — it's not purely a class proxy. `Age` is missing for ~20%, and missingness correlates with class (28% missing in 3rd vs 6% in 2nd), which means *not* missing at random.

## Feature engineering

| Feature | Why |
|---|---|
| **Title** (Mr/Mrs/Miss/Master/Rare from Name) | Captures age, gender, marital status, social rank in one variable. `Master` (boys) is the key add — survival 57.5%, isolating male children from `Mr` (15.7%). |
| **FamilySize** (`SibSp + Parch + 1`) | Non-monotonic survival: singletons and groups ≥ 5 both fared worse; size 2-4 was the sweet spot (55–72%). |
| **IsAlone** (FamilySize == 1) | Explicit flag for the singleton penalty. |
| **HasCabin** (Cabin not null) | Independent of Pclass — see EDA finding #3. |
| **Deck** (first letter of Cabin) | Carries top-deck-vs-lower-deck signal. In practice most of the model uses just `Deck_Unknown` (i.e., the same info as `HasCabin`). |
| **FarePerPerson** (Fare / FamilySize) | Tickets often cover families; raw Fare overstates per-capita wealth for large groups. |
| **AgeBin** (Child/Teen/YA/Middle/Senior) | Helps linear models more than trees; trees find their own splits. Kept for completeness; ablation would likely drop it without loss. |
| **AgeMissing** (flag) | Missingness is mildly predictive even after imputation. |

**Age imputation**: median by `(Title, Pclass)`, fit on train only. A "Master" in 3rd class imputes to age 4, not the global median of 28 — a much more honest fill. All stats are derived from the training set and re-applied on test (no leakage).

## Model comparison

5-fold stratified CV, seed 42, full one-hot encoded feature set (34 columns):

| Model | Mean acc | Std |
|---|---|---|
| Logistic Regression (scaled) | 0.8271 | 0.0158 |
| Random Forest (n=400) | 0.8136 | 0.0294 |
| Gradient Boosting (default) | 0.8361 | 0.0132 |
| **Gradient Boosting (tuned)** | **0.8395** | **0.0195** |

Two things worth noting:
- **LogReg is within 1pp of GB.** The engineered features are linearly separable enough that you don't strictly need an ensemble.
- **Tuning gained 0.34pp.** A 24-combo grid (depth × lr × n_est × min_leaf) found `lr=0.05, depth=4, min_samples_leaf=5, n_est=100` as best, but the top-5 combos were all within 0.5pp. The accuracy ceiling here is about features, not hyperparameters.

RF importances split 45% engineered / 55% raw — engineered features earn nearly half the model's attention. The two highest engineered are `FarePerPerson` and `Title_Mr`.

## Where the model fails

OOF classification report (tuned GB):

```
              precision    recall    f1     support
Died (0)        0.852      0.894    0.873     549
Survived (1)    0.816      0.752    0.782     342
```

The model is recall-asymmetric: it catches 89% of deaths but only 75% of survivors — biased toward the majority class. **85 FN vs 58 FP.**

Errors are not spread evenly. Two systematic failure modes account for most mistakes:

| Group | n | FN rate | FP rate | Failure mode |
|---|---|---|---|---|
| **Male, 1st class** | 122 | **21.3%** | 12.3% | Wealthy man who survived — model defaults to "male → died" |
| **Female, 3rd class** | 144 | 11.1% | **19.4%** | 3rd-class woman who died — model defaults to "female → survived" |

The 50/50 survival rate among 3rd-class women is essentially a coin flip with the features we have. The model has no way to know which 3rd-class `Miss` was near the boats and which was in the bow. Same problem for 1st-class men — Title and class are not enough to distinguish the ~37% who survived from the ~63% who didn't.

Notably, `Fare` does *not* separate errors (FN rate is flat across fare quartiles: 7.6/11.6/9.9/9.0%), so adding more price-derived features won't help.

## Limitations and honest assessment

This is a process demonstration, not a Kaggle-winning solution. Specific limitations:

- **No ticket-group features.** Passengers sharing a `Ticket` traveled together (extended family, servants, friends). Knowing whether a person's ticket-mates survived is the strongest signal we left on the table — it directly attacks both failure modes above. The reason it's a judgement call: computing it naively over the full dataset leaks information across train/test, and computing it cleanly requires care.
- **No stacking or model blending.** A weighted LogReg + GB ensemble would likely add 0.5–1pp at the cost of explainability.
- **Single train/test split for hyperparameter selection.** We used CV scores, but didn't hold out a separate validation set for final model selection — there's a small risk of overfitting to the CV protocol.
- **`AgeBin` and individual `Deck_*` columns add noise.** Importance scores suggest dropping them; we kept them for the writeup.

## What I'd try with more time

In order of expected payoff:

1. **Ticket-group features** — `TicketGroupSize` and a leakage-safe `GroupSurvivalRate` (computed only from co-traveling passengers known to be in the training set). Highest-leverage single addition.
2. **Surname-based family grouping** — `Name` parsing can catch related passengers traveling under different tickets. Combined with #1, this builds a "social graph" of who's connected to whom.
3. **Threshold tuning + cost-sensitive evaluation.** The current 0.5 threshold is roughly optimal for accuracy, but if the use case had asymmetric costs (e.g., "we'd rather predict death and be wrong than miss a survivor"), we'd shift it and re-tune.
4. **Stacking**: blend tuned GB, LogReg, and a small RF via a meta-learner. Reliable, modest gain (0.5-1pp).
5. **External data**: the public Titanic passenger manifest includes lifeboat assignments and cabin locations not in the Kaggle CSV. Joining that data would resolve the female-3rd-class ambiguity directly. Outside the spirit of the exercise, but the obvious way to push past 85%.
6. **Neural net**: a small MLP or TabTransformer on the same features. On 891 rows, I don't expect it to beat GB — likely overfits — but worth confirming via CV.

## Files

- `preprocess.py` — `fit_stats(train)` and `transform(df, stats)` for leakage-safe feature engineering.
- `eda.py`, `eda_missing.py` — exploratory analysis.
- `models.py` — 3-model CV comparison.
- `tune.py` — grid search + error analysis.
- `predict.py` — final pipeline: train + write `submission.csv`.
- `submission.csv` — 418 predictions for the Kaggle test set (predicted survival rate 37.6%, close to the training rate of 38.4%).
