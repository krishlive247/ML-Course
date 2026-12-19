"""
Part 2: Regression on a real dataset (medical insurance charges).

Question: can we predict a person's yearly medical insurance bill from
age, sex, BMI, number of children, smoker status and region?

Steps:
  1. Load data, look at the target
  2. Train/test split                      <- BEFORE fitting anything (Part 1!)
  3. Preprocessing: one-hot encode categoricals, scale numerics
  4. Multiple linear regression: read the coefficients
  5. Train six regression models with the same preprocessing (Pipelines)
  6. Evaluate: R^2, adjusted R^2, MAE, RMSE, and 5-fold cross-validation
  7. Look at the best model: feature importances and example predictions

Run:  python regression_models.py
Data: data/insurance.csv (1,338 rows) from
      https://github.com/stedy/Machine-Learning-with-R-datasets
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.model_selection import cross_val_score, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

DATA = Path(__file__).parent / "data" / "insurance.csv"
pd.set_option("display.width", 120)
pd.set_option("display.max_columns", 20)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


def adjusted_r2(r2, n_rows, n_features):
    """R^2 penalised for the number of features. Adding a useless feature
    can only push plain R^2 up; adjusted R^2 goes DOWN unless it helps."""
    return 1 - (1 - r2) * (n_rows - 1) / (n_rows - n_features - 1)


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
section("1. Load the data")
df = pd.read_csv(DATA)
print(f"Shape: {df.shape}")
print(df.head())
print(f"\nMissing values: {df.isna().sum().sum()}")
print("\nTarget 'charges':")
print(df["charges"].describe().round(0))
print("\nAverage charges, smokers vs non-smokers:")
print(df.groupby("smoker")["charges"].mean().round(0))

numeric_features = ["age", "bmi", "children"]
categorical_features = ["sex", "smoker", "region"]
X = df[numeric_features + categorical_features]
y = df["charges"]

# ---------------------------------------------------------------------------
# 2. Split
# ---------------------------------------------------------------------------
section("2. Train/test split (80/20)")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
print(f"Train: {X_train.shape}   Test: {X_test.shape}")

# ---------------------------------------------------------------------------
# 3. Preprocessing (same recipe as Part 1)
#    drop="first" avoids the "dummy variable trap" for linear models:
#    with sex_female AND sex_male, one is always 1 - the other, so the
#    coefficients can't be pinned down. Keep k-1 columns per category.
# ---------------------------------------------------------------------------
section("3. Preprocessing")
preprocess = ColumnTransformer(
    [
        ("num", StandardScaler(), numeric_features),
        ("cat", OneHotEncoder(drop="first"), categorical_features),
    ]
)
X_train_t = preprocess.fit_transform(X_train)
feature_names = preprocess.get_feature_names_out()
print(f"{X_train.shape[1]} raw columns -> {X_train_t.shape[1]} features:")
print(list(feature_names))

# ---------------------------------------------------------------------------
# 4. Multiple linear regression: y = b0 + b1*x1 + ... + bn*xn
#    Numeric features are scaled, so their coefficient = change in charges
#    for +1 standard deviation. Category coefficients = difference vs the
#    dropped (baseline) category.
# ---------------------------------------------------------------------------
section("4. Multiple linear regression coefficients")
mlr = LinearRegression().fit(X_train_t, y_train)
coefs = pd.Series(mlr.coef_, index=feature_names).sort_values(key=abs, ascending=False)
print(f"Intercept: {mlr.intercept_:,.0f}")
print(coefs.round(0).to_string())

# ---------------------------------------------------------------------------
# 5. Six models, same preprocessing, each wrapped in a Pipeline so the
#    preprocessing is fit on training data only, every time.
# ---------------------------------------------------------------------------
section("5. Train six models")


def make(model, scale_y=False):
    pipe = Pipeline([("prep", preprocess), ("model", model)])
    if scale_y:
        # SVR is sensitive to the scale of the TARGET too, so standardise y
        return TransformedTargetRegressor(regressor=pipe, transformer=StandardScaler())
    return pipe


models = {
    "Multiple linear": make(LinearRegression()),
    "Polynomial (deg 2)": Pipeline(
        [
            ("prep", preprocess),
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("model", LinearRegression()),
        ]
    ),
    "SVR (rbf)": make(SVR(kernel="rbf", C=10), scale_y=True),
    "Decision tree": make(DecisionTreeRegressor(random_state=42)),
    "Decision tree (depth 4)": make(DecisionTreeRegressor(max_depth=4, random_state=42)),
    "Random forest": make(RandomForestRegressor(n_estimators=300, min_samples_leaf=5, random_state=42)),
}
for name, model in models.items():
    model.fit(X_train, y_train)
    print(f"fitted {name}")

# ---------------------------------------------------------------------------
# 6. Evaluate
#    R^2   : share of the variance in charges the model explains (1 = perfect)
#    MAE   : average absolute error, in dollars
#    RMSE  : like MAE but punishes big misses more
#    adj R^2: computed with the 8 base features for every model, to keep
#            it simple (the polynomial model really uses 44)
#    CV R^2: mean R^2 over 5 different train/validation splits of the
#            TRAINING set, a more stable estimate than one test split
# ---------------------------------------------------------------------------
section("6. Evaluate on the test set")
n_test, n_feat = len(X_test), X_train_t.shape[1]
rows = []
for name, model in models.items():
    pred = model.predict(X_test)
    r2 = r2_score(y_test, pred)
    train_r2 = r2_score(y_train, model.predict(X_train))
    cv = cross_val_score(model, X_train, y_train, cv=5, scoring="r2")
    rows.append(
        {
            "model": name,
            "train R2": train_r2,
            "test R2": r2,
            "adj R2": adjusted_r2(r2, n_test, n_feat),
            "CV R2": cv.mean(),
            "MAE $": mean_absolute_error(y_test, pred),
            "RMSE $": np.sqrt(mean_squared_error(y_test, pred)),
        }
    )
results = pd.DataFrame(rows).set_index("model").sort_values("test R2", ascending=False)
print(results.round({"train R2": 3, "test R2": 3, "adj R2": 3, "CV R2": 3, "MAE $": 0, "RMSE $": 0}).to_string())
print(f"\nBaseline (always predict the training mean): MAE ${mean_absolute_error(y_test, np.full(n_test, y_train.mean())):,.0f}")
print(
    "\nNote the unlimited decision tree: train R2 = 0.998 but much lower test R2."
    "\nThat gap is OVERFITTING: it memorised the training rows. Limiting depth"
    "\nor averaging many trees (random forest) fixes most of it."
)

# ---------------------------------------------------------------------------
# 7. Best model in detail
# ---------------------------------------------------------------------------
best_name = results.index[0]
section(f"7. Best model: {best_name}")
forest = models["Random forest"]
importances = pd.Series(
    forest.named_steps["model"].feature_importances_, index=feature_names
).sort_values(ascending=False)
print("Random forest feature importances (share of total):")
print(importances.round(3).to_string())

examples = pd.DataFrame(
    {
        "age": [30, 30, 55, 55],
        "sex": ["male"] * 4,
        "bmi": [25.0, 25.0, 33.0, 33.0],
        "children": [1, 1, 2, 2],
        "smoker": ["no", "yes", "no", "yes"],
        "region": ["northeast"] * 4,
    }
)
examples["predicted $"] = models[best_name].predict(examples).round(0)
print("\nWhat-if predictions:")
print(examples.to_string(index=False))
