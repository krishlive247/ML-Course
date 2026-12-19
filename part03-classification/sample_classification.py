"""
Part 3: Classification, follow-along answer (matches the step-by-step guide in README.md).

Data: data/ad_purchases.csv (400 made-up social network users)
      Age, EstimatedSalary -> Purchased (1 = bought the product after seeing the ad)

Part A: Logistic regression end to end (split, scale, fit, predict, confusion matrix)
Part B: The same workflow for six more classifiers
          KNN, linear SVM, kernel SVM, naive Bayes, decision tree, random forest
Part C: Draw every model's decision boundary on one picture

Run:  python sample_classification.py
Makes: logistic_regression_boundary.png, decision_boundaries.png
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # save plots to files, no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import ListedColormap
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, confusion_matrix
from sklearn.model_selection import train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
np.set_printoptions(precision=3, suppress=True)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ===========================================================================
# Part A: Logistic regression, one step at a time
# ===========================================================================
section("Step 2: Load ad_purchases.csv")
dataset = pd.read_csv(HERE / "data" / "ad_purchases.csv")
print(dataset.head())
X = dataset[["Age", "EstimatedSalary"]].to_numpy()
y = dataset["Purchased"].to_numpy()
print(f"X shape {X.shape}, y shape {y.shape}")
print(f"Share who bought: {y.mean():.1%}")

section("Step 3: Split 75/25 (stratify keeps the same buyer share in both)")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
print(f"train {len(X_train)} rows, test {len(X_test)} rows")

section("Step 4: Scale the features (fit on train only!)")
sc = StandardScaler()
X_train_s = sc.fit_transform(X_train)
X_test_s = sc.transform(X_test)
print("first 3 scaled training rows:\n", X_train_s[:3])

section("Step 5: Fit logistic regression")
classifier = LogisticRegression(random_state=0)
classifier.fit(X_train_s, y_train)
print(f"intercept b0 = {classifier.intercept_[0]:.3f}")
print(f"weights   b  = {classifier.coef_[0]}  (Age, Salary, in scaled units)")

section("Step 6: Predict one new person: age 30, salary 87,000")
new_person = sc.transform([[30, 87000]])  # always scale new data the same way
print(f"P(buy) = {classifier.predict_proba(new_person)[0, 1]:.3f}")
print(f"class  = {classifier.predict(new_person)[0]}")

section("Step 7: Predict the test set: confusion matrix and accuracy")
y_pred = classifier.predict(X_test_s)
print("first 10 (predicted, actual):")
print(np.column_stack([y_pred, y_test])[:10])
cm = confusion_matrix(y_test, y_pred)
print("\nconfusion matrix  [[TN FP]\n                   [FN TP]]")
print(cm)
print(f"accuracy = {accuracy_score(y_test, y_pred):.3f}")

# ---------------------------------------------------------------------------
# Decision boundary helper: colour every point of a fine grid by the class
# the model predicts there. The line between the two colours IS the boundary.
# ---------------------------------------------------------------------------
age_grid, sal_grid = np.meshgrid(
    np.arange(15, 65, 0.25), np.arange(10_000, 155_000, 500)
)
grid = np.column_stack([age_grid.ravel(), sal_grid.ravel()])
grid_s = sc.transform(grid)
BG = ListedColormap(["#f4c7c3", "#c6e2c6"])
DOTS = ListedColormap(["#c0392b", "#1e8449"])


def plot_boundary(ax, model, title):
    zz = model.predict(grid_s).reshape(age_grid.shape)
    ax.contourf(age_grid, sal_grid, zz, alpha=0.8, cmap=BG)
    ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=DOTS, s=14, edgecolor="k", linewidth=0.3)
    ax.set_title(title, fontsize=10)
    ax.set_xlabel("Age")
    ax.set_ylabel("Estimated salary")


section("Step 8: Plot the decision boundary")
fig, ax = plt.subplots(figsize=(6, 4.5))
plot_boundary(ax, classifier, "Logistic regression (test set)\nred = did not buy, green = bought")
fig.tight_layout()
fig.savefig(HERE / "logistic_regression_boundary.png", dpi=100)
print("saved logistic_regression_boundary.png  (a straight line)")

# ===========================================================================
# Part B: Same recipe, six more classifiers
# ===========================================================================
section("Steps 9-14: Six more classifiers, same split and scaling")
models = {
    "Logistic regression": classifier,
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2),
    "SVM (linear)": SVC(kernel="linear", random_state=0),
    "Kernel SVM (rbf)": SVC(kernel="rbf", random_state=0),
    "Naive Bayes": GaussianNB(),
    "Decision tree": DecisionTreeClassifier(criterion="entropy", random_state=0),
    "Random forest": RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0),
}
rows = []
for name, model in models.items():
    model.fit(X_train_s, y_train)
    pred = model.predict(X_test_s)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    rows.append({
        "model": name,
        "train acc": accuracy_score(y_train, model.predict(X_train_s)),
        "test acc": accuracy_score(y_test, pred),
        "TN": tn, "FP": fp, "FN": fn, "TP": tp,
    })
results = pd.DataFrame(rows).sort_values("test acc", ascending=False)
print(results.to_string(index=False, float_format="%.3f"))

# ===========================================================================
# Part C: All seven boundaries side by side
# ===========================================================================
section("Step 15: Compare the decision boundaries")
fig, axes = plt.subplots(2, 4, figsize=(17, 8))
for ax, (name, model) in zip(axes.ravel(), models.items()):
    acc = accuracy_score(y_test, model.predict(X_test_s))
    plot_boundary(ax, model, f"{name}  (test acc {acc:.2f})")
axes.ravel()[-1].axis("off")
fig.suptitle("Decision boundaries on the test set: red = did not buy, green = bought")
fig.tight_layout()
fig.savefig(HERE / "decision_boundaries.png", dpi=90)
print("saved decision_boundaries.png")
print("Straight lines: logistic regression, linear SVM.  Curves: kernel SVM, naive Bayes.")
print("Ragged/boxy: KNN, decision tree, random forest.")
