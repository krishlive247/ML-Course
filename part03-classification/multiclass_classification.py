"""
Part 3: Multiclass classification (3 classes instead of 2).

Question: from 13 chemical measurements of a wine, which of three grape
cultivars (growers) did it come from?

Steps:
  1. Load data, look at the three classes
  2. Train/test split (stratified)
  3. Logistic regression (softmax / multinomial): one probability per class
  4. One-vs-rest vs softmax: two ways to turn a binary model into a multiclass one
  5. The same seven classifiers as before: they all handle 3 classes as-is
  6. Evaluate: 3x3 confusion matrix, per-class precision/recall/F1,
     macro vs weighted averages
  7. Draw the 3-class decision boundaries using two features

Run:  python multiclass_classification.py
Makes: multiclass_boundaries.png
Data: data/wine.csv (178 rows) - the UCI Wine dataset, as shipped with
      scikit-learn (sklearn.datasets.load_wine).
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
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.multiclass import OneVsRestClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

HERE = Path(__file__).parent
pd.set_option("display.width", 140)
np.set_printoptions(precision=3, suppress=True)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
section("1. Load the data")
df = pd.read_csv(HERE / "data" / "wine.csv")
print(f"Shape: {df.shape}  (13 chemical measurements + cultivar)")
print(df.iloc[:5, [0, 6, 9, 12, -1]])
print("\nClass balance:")
print(df["cultivar"].value_counts().sort_index())
print("\nAverage of a few features by class:")
print(df.groupby("cultivar")[["alcohol", "flavanoids", "color_intensity", "proline"]].mean().round(2))

X = df.drop(columns="cultivar")
y = df["cultivar"]  # text labels are fine: scikit-learn classifiers accept them directly
classes = sorted(y.unique())

# ---------------------------------------------------------------------------
# 2. Split
# ---------------------------------------------------------------------------
section("2. Train/test split (75/25, stratified)")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
print(f"train {len(X_train)} rows, test {len(X_test)} rows")
print("test rows per class:", y_test.value_counts().sort_index().to_dict())

# ---------------------------------------------------------------------------
# 3. Softmax logistic regression
# ---------------------------------------------------------------------------
section("3. Logistic regression (softmax): one probability per class")
softmax = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000))])
softmax.fit(X_train, y_train)
print("classes_:", list(softmax.classes_))
print("coef_ shape:", softmax.named_steps["model"].coef_.shape, " <- one row of 13 weights PER CLASS")

proba = softmax.predict_proba(X_test)
print("\nFirst 5 test wines: probability for each class (each row sums to 1)")
first5 = pd.DataFrame(proba[:5].round(3), columns=classes)
first5["predicted"] = softmax.predict(X_test)[:5]
first5["actual"] = y_test.to_numpy()[:5]
print(first5.to_string(index=False))

# ---------------------------------------------------------------------------
# 4. One-vs-rest vs softmax
# ---------------------------------------------------------------------------
section("4. One-vs-rest (3 separate yes/no models) vs softmax (one joint model)")
ovr = Pipeline([("scale", StandardScaler()),
                ("model", OneVsRestClassifier(LogisticRegression(max_iter=5000)))])
ovr.fit(X_train, y_train)
print(f"OvR trained {len(ovr.named_steps['model'].estimators_)} binary models: "
      + ", ".join(f"'{c}' vs rest" for c in classes))
for name, pipe in [("softmax", softmax), ("one-vs-rest", ovr)]:
    print(f"{name:12s} test accuracy {accuracy_score(y_test, pipe.predict(X_test)):.3f}")

# ---------------------------------------------------------------------------
# 5. Seven classifiers
# ---------------------------------------------------------------------------
section("5. Seven classifiers on 3 classes (each: StandardScaler -> model)")
models = {
    "Logistic regression": LogisticRegression(max_iter=5000),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM (linear)": SVC(kernel="linear", random_state=0),   # one-vs-one inside: 3 pairs
    "Kernel SVM (rbf)": SVC(kernel="rbf", random_state=0),
    "Naive Bayes": GaussianNB(),
    "Decision tree": DecisionTreeClassifier(random_state=0),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=0),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rows, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    pred = pipe.predict(X_test)
    rows.append({
        "model": name,
        "train acc": accuracy_score(y_train, pipe.predict(X_train)),
        "test acc": accuracy_score(y_test, pred),
        "CV acc": cross_val_score(pipe, X_train, y_train, cv=cv).mean(),
        "macro F1": f1_score(y_test, pred, average="macro"),
        "errors": int((pred != y_test).sum()),
    })
results = pd.DataFrame(rows).sort_values(["test acc", "CV acc"], ascending=False)
print(results.to_string(index=False, float_format="%.3f"))

# ---------------------------------------------------------------------------
# 6. A 3x3 confusion matrix and per-class scores
# ---------------------------------------------------------------------------
name = "Decision tree"  # the one that makes mistakes, so there is something to read
section(f"6. {name}: 3x3 confusion matrix and per-class report")
pred = fitted[name].predict(X_test)
cm = pd.DataFrame(confusion_matrix(y_test, pred, labels=classes),
                  index=[f"actual {c}" for c in classes],
                  columns=[f"pred {c}" for c in classes])
print(cm)
print("\nDiagonal = correct. Off-diagonal = which class got mistaken for which.\n")
print(classification_report(y_test, pred, digits=3))
print("macro avg    = plain average of the 3 classes (each class counts equally)")
print("weighted avg = average weighted by how many test rows each class has")

# ---------------------------------------------------------------------------
# 7. Decision boundaries with two features
# ---------------------------------------------------------------------------
section("7. Draw 3-class boundaries using two features: flavanoids and proline")
two = ["flavanoids", "proline"]
X2_train, X2_test = X_train[two].to_numpy(), X_test[two].to_numpy()
code = {c: i for i, c in enumerate(classes)}
y2_test = y_test.map(code).to_numpy()
fx, fy = np.meshgrid(np.linspace(0, 5.5, 300), np.linspace(200, 1750, 300))
grid = np.column_stack([fx.ravel(), fy.ravel()])
BG = ListedColormap(["#f4c7c3", "#c6e2c6", "#c9d7f2"])
DOTS = ListedColormap(["#c0392b", "#1e8449", "#2457a8"])

show = ["Logistic regression", "KNN (k=5)", "Kernel SVM (rbf)", "Random forest"]
fig, axes = plt.subplots(1, 4, figsize=(18, 4.3))
for ax, name in zip(axes, show):
    pipe = Pipeline([("scale", StandardScaler()), ("model", models[name])]).fit(X2_train, y_train)
    zz = pd.Series(pipe.predict(grid)).map(code).to_numpy().reshape(fx.shape)
    ax.contourf(fx, fy, zz, alpha=0.8, cmap=BG, levels=[-0.5, 0.5, 1.5, 2.5])
    ax.scatter(X2_test[:, 0], X2_test[:, 1], c=y2_test, cmap=DOTS, vmin=0, vmax=2,
               s=18, edgecolor="k", linewidth=0.3)
    acc = accuracy_score(y_test, pipe.predict(X2_test))
    ax.set_title(f"{name} (2 features, test acc {acc:.2f})", fontsize=10)
    ax.set_xlabel("flavanoids")
axes[0].set_ylabel("proline")
fig.suptitle("Three classes: red = cultivar_1, green = cultivar_2, blue = cultivar_3 (test set)")
fig.tight_layout()
fig.savefig(HERE / "multiclass_boundaries.png", dpi=90)
print("saved multiclass_boundaries.png")
print("With 3 classes the plane is split into 3 regions; each model draws the borders its own way.")
