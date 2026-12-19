"""
Part 2: Regression, follow-along answer (matches the step-by-step guide in README.md).

Part A: Simple linear regression    data/salary_data.csv      (Salary vs YearsExperience)
Part B: Five models on one curve    data/position_salaries.csv (Salary vs Level)
          linear, polynomial, SVR, decision tree, random forest
          -> "what should we pay someone at level 6.5?"

Run:  python sample_regression.py
Makes: simple_linear_regression.png, position_models.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import PolynomialFeatures, StandardScaler
from sklearn.svm import SVR
from sklearn.tree import DecisionTreeRegressor

HERE = Path(__file__).parent
np.set_printoptions(precision=2, suppress=True)


def section(title):
    print(f"\n{'=' * 60}\n{title}\n{'=' * 60}")


# ===========================================================================
# Part A: Simple linear regression  (Salary = b0 + b1 * YearsExperience)
# ===========================================================================
section("Step 1-2: Load salary_data.csv")
dataset = pd.read_csv(HERE / "data" / "salary_data.csv")
X = dataset[["YearsExperience"]].to_numpy()  # 2D: (30, 1). sklearn wants a table, not a list
y = dataset["Salary"].to_numpy()  # 1D: (30,)
print(f"X shape {X.shape}, y shape {y.shape}")

section("Step 3: Split 80/20")
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
print(f"train {len(X_train)} rows, test {len(X_test)} rows")

section("Step 4: Fit the line on the training set")
regressor = LinearRegression()
regressor.fit(X_train, y_train)
print(f"intercept b0 = {regressor.intercept_:,.0f}   (salary at 0 years)")
print(f"slope     b1 = {regressor.coef_[0]:,.0f}   (extra salary per year)")

section("Step 5: Predict the test set and score it")
y_pred = regressor.predict(X_test)
print(pd.DataFrame({"years": X_test[:, 0], "actual": y_test, "predicted": y_pred.round(0)}))
print(f"\nR^2 on test set: {r2_score(y_test, y_pred):.3f}")
print(f"Prediction for 12 years: {regressor.predict([[12]])[0]:,.0f}")

section("Step 6: Plot")
fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
line_x = np.linspace(0, 11, 100).reshape(-1, 1)
for ax, (Xs, ys, name) in zip(axes, [(X_train, y_train, "Training set"), (X_test, y_test, "Test set")]):
    ax.scatter(Xs, ys, color="tab:red", label="actual")
    ax.plot(line_x, regressor.predict(line_x), color="tab:blue", label="fitted line (from train)")
    ax.set_title(f"Salary vs Experience ({name})")
    ax.set_xlabel("Years of experience")
axes[0].set_ylabel("Salary")
axes[0].legend()
fig.tight_layout()
fig.savefig(HERE / "simple_linear_regression.png", dpi=100)
print("saved simple_linear_regression.png")

# ===========================================================================
# Part B: Non-linear data, five models.  No train/test split here: only
# 10 rows, and the goal is to see the SHAPE each model draws.
# ===========================================================================
section("Step 7: Load position_salaries.csv")
dataset = pd.read_csv(HERE / "data" / "position_salaries.csv")
X = dataset[["Level"]].to_numpy()
y = dataset["Salary"].to_numpy()
print(dataset)
level = [[6.5]]
predictions = {}

section("Step 8: Linear vs polynomial regression")
lin_reg = LinearRegression().fit(X, y)
predictions["Linear"] = lin_reg.predict(level)[0]

poly = PolynomialFeatures(degree=4)  # makes columns 1, x, x^2, x^3, x^4
X_poly = poly.fit_transform(X)
poly_reg = LinearRegression().fit(X_poly, y)  # still "linear" in the coefficients
predictions["Polynomial (deg 4)"] = poly_reg.predict(poly.transform(level))[0]
print(f"first row of X_poly: {X_poly[0]}")

section("Step 9: Support vector regression (needs feature scaling!)")
sc_X, sc_y = StandardScaler(), StandardScaler()
X_s = sc_X.fit_transform(X)
y_s = sc_y.fit_transform(y.reshape(-1, 1)).ravel()
svr = SVR(kernel="rbf").fit(X_s, y_s)
svr_pred_s = svr.predict(sc_X.transform(level))
predictions["SVR (rbf)"] = sc_y.inverse_transform(svr_pred_s.reshape(-1, 1))[0, 0]

section("Step 10: Decision tree and random forest (no scaling needed)")
tree = DecisionTreeRegressor(random_state=0).fit(X, y)
predictions["Decision tree"] = tree.predict(level)[0]
forest = RandomForestRegressor(n_estimators=100, random_state=0).fit(X, y)
predictions["Random forest (100 trees)"] = forest.predict(level)[0]

section("Step 11: Compare predictions for level 6.5")
for name, value in predictions.items():
    print(f"{name:<28}{value:>12,.0f}")

grid = np.arange(1, 10.01, 0.01).reshape(-1, 1)
curves = {
    "Linear": lin_reg.predict(grid),
    "Polynomial (deg 4)": poly_reg.predict(poly.transform(grid)),
    "SVR (rbf)": sc_y.inverse_transform(svr.predict(sc_X.transform(grid)).reshape(-1, 1)).ravel(),
    "Decision tree": tree.predict(grid),
    "Random forest (100 trees)": forest.predict(grid),
}
fig, axes = plt.subplots(1, 5, figsize=(20, 4), sharey=True)
for ax, (name, curve) in zip(axes, curves.items()):
    ax.scatter(X, y, color="tab:red")
    ax.plot(grid, curve, color="tab:blue")
    ax.set_title(name)
    ax.set_xlabel("Level")
axes[0].set_ylabel("Salary")
fig.tight_layout()
fig.savefig(HERE / "position_models.png", dpi=100)
print("\nsaved position_models.png")
