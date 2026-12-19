"""
Part 1: Data Preprocessing on the Titanic dataset.

Goal: turn a raw, messy table into numbers a model can learn from.
Steps (in the order you should always do them):
  1. Load the data and split features (X) from the target (y)
  2. Split into training and test sets          <- BEFORE fitting anything
  3. Handle missing values                       (fit on train, apply to both)
  4. Encode categorical data                     (fit on train, apply to both)
  5. Feature scaling                             (fit on train, apply to both)
Then the same thing again in 10 lines with a scikit-learn Pipeline.

Run:  python data_preprocessing.py
Data: data/titanic.csv (from https://github.com/mwaskom/seaborn-data)
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

DATA = Path(__file__).parent / "data" / "titanic.csv"
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# 1. Load data, pick features and target
# ---------------------------------------------------------------------------
section("1. Load the data")
df = pd.read_csv(DATA)
print(f"Shape: {df.shape}")

numeric_features = ["age", "fare", "sibsp", "parch"]
categorical_features = ["pclass", "sex", "embarked"]
target = "survived"

X = df[numeric_features + categorical_features]
y = df[target]
print(X.head())
print("\nMissing values per column:")
print(X.isna().sum())

# ---------------------------------------------------------------------------
# 2. Train/test split
#    Do this FIRST. Anything you "learn" from the data (a mean, a category
#    list, a scale) must come from the training set only, or test-set
#    information leaks into the model and your score is too optimistic.
# ---------------------------------------------------------------------------
section("2. Train/test split (80/20, stratified on the target)")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"Train: {X_train.shape}, Test: {X_test.shape}")
print(f"Survival rate  train={y_train.mean():.3f}  test={y_test.mean():.3f}")

# ---------------------------------------------------------------------------
# 3. Missing values
#    age      -> median (robust to outliers, ~20% missing)
#    embarked -> most frequent port (only 2 missing)
# ---------------------------------------------------------------------------
section("3. Handle missing values")
num_imputer = SimpleImputer(strategy="median")
cat_imputer = SimpleImputer(strategy="most_frequent")

X_train_num = num_imputer.fit_transform(X_train[numeric_features])
X_test_num = num_imputer.transform(X_test[numeric_features])
X_train_cat = cat_imputer.fit_transform(X_train[categorical_features])
X_test_cat = cat_imputer.transform(X_test[categorical_features])

print("Learned numeric medians :", {k: round(float(v), 2) for k, v in zip(numeric_features, num_imputer.statistics_)})
print("Learned category modes  :", {k: v.item() if hasattr(v, "item") else v for k, v in zip(categorical_features, cat_imputer.statistics_)})
print("Missing after imputation:", int(np.isnan(X_train_num).sum()), "numeric,",
      int(pd.isna(X_train_cat).sum()), "categorical")

# ---------------------------------------------------------------------------
# 4. Encode categorical data
#    One-hot encoding: one 0/1 column per category, so the model does not
#    think "C" < "Q" < "S". drop="if_binary" turns sex into a single column.
#    handle_unknown="ignore": a category never seen in training becomes all 0s.
# ---------------------------------------------------------------------------
section("4. Encode categorical data (one-hot)")
encoder = OneHotEncoder(drop="if_binary", handle_unknown="ignore", sparse_output=False)
X_train_cat_enc = encoder.fit_transform(X_train_cat)
X_test_cat_enc = encoder.transform(X_test_cat)
cat_names = list(encoder.get_feature_names_out(categorical_features))
print("New columns:", cat_names)
print(pd.DataFrame(X_train_cat_enc[:5], columns=cat_names).astype(int))

# ---------------------------------------------------------------------------
# 5. Feature scaling
#    Standardisation: z = (x - mean) / std  -> mean 0, std 1.
#    Without it, fare (0-512) dominates sibsp (0-8) in distance- and
#    gradient-based models. Only scale the numeric columns; the 0/1 dummies
#    are already on a sensible scale.
# ---------------------------------------------------------------------------
section("5. Feature scaling (standardisation)")
scaler = StandardScaler()
X_train_num_sc = scaler.fit_transform(X_train_num)
X_test_num_sc = scaler.transform(X_test_num)

before = pd.DataFrame(X_train_num, columns=numeric_features).describe().loc[["mean", "std", "min", "max"]]
after = pd.DataFrame(X_train_num_sc, columns=numeric_features).describe().loc[["mean", "std", "min", "max"]]
print("Before scaling (train):\n", before.round(2))
print("\nAfter scaling (train):\n", after.round(2))
test_means = X_test_num_sc.mean(axis=0).round(2)
print("\nTest-set means after scaling (close to, not exactly, 0):", {k: float(v) for k, v in zip(numeric_features, test_means)})

X_train_ready = np.hstack([X_train_num_sc, X_train_cat_enc])
X_test_ready = np.hstack([X_test_num_sc, X_test_cat_enc])
feature_names = numeric_features + cat_names
print(f"\nFinal matrices: train {X_train_ready.shape}, test {X_test_ready.shape}")
print(pd.DataFrame(X_train_ready[:5], columns=feature_names).round(2))

# ---------------------------------------------------------------------------
# 6. The same thing, the way you'd write it in real projects: a Pipeline.
#    ColumnTransformer applies different steps to different columns, and the
#    Pipeline guarantees fit happens on training data only.
# ---------------------------------------------------------------------------
section("6. Same steps as a Pipeline (+ a quick model to prove it's model-ready)")
preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                      ("scale", StandardScaler())]), numeric_features),
    ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                      ("onehot", OneHotEncoder(drop="if_binary", handle_unknown="ignore"))]),
     categorical_features),
])
model = Pipeline([("prep", preprocess), ("clf", LogisticRegression(max_iter=1000))])
model.fit(X_train, y_train)

manual_match = np.allclose(preprocess.transform(X_test), X_test_ready)
print("Pipeline output matches the manual steps:", manual_match)
print(f"Logistic regression test accuracy: {model.score(X_test, y_test):.3f}")
print(f"Baseline (always predict 'died'):  {1 - y_test.mean():.3f}")
