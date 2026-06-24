# Random Forest from Scratch

A full Random Forest ensemble built on top of a custom Decision Tree — no scikit-learn for the core logic.

## What's implemented

- **Bootstrap sampling** — each tree trains on a random sample with replacement
- **Feature subsampling** — each split considers `m = sqrt(total_features)` features, reducing tree correlation
- **Stratified k-fold cross-validation** — folds are balanced by class, giving unbiased accuracy estimates on imbalanced datasets
- **Majority vote** — final prediction aggregates across all `ntree` trees
- **Full evaluation suite** — accuracy, precision, recall, and F1 score computed per class and macro-averaged

## Why this matters

Random Forests improve on single Decision Trees by reducing variance through ensembling. The key insight: individually weak but *decorrelated* trees average out each other's errors.

## Usage

```python
from RandomForest import RandomForest

rf = RandomForest(ntree=50, folds=5, gini=True, heuristic=True)
avg_acc, avg_prec, avg_recall, avg_f1 = rf.train(X, y)
print(f"Accuracy: {avg_acc:.4f} | F1: {avg_f1:.4f}")

prediction = rf.predict(X_test.iloc[0])
```

## Files

| File | Description |
|------|-------------|
| `RandomForest.py` | Core ensemble implementation |
| `main.py` | Training entry point with result reporting |

## Tech

Python · NumPy · Pandas
