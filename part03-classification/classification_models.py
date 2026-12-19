"""
Part 3: Classification on a real dataset (breast cancer diagnosis).

Question: from 30 measurements of cell nuclei in a breast mass biopsy image,
can we tell whether the tumour is malignant or benign?

Steps:
  1. Load data, look at the classes
  2. Train/test split (stratified)          <- BEFORE fitting anything (Part 1!)
  3. Logistic regression: read the coefficients and probabilities
  4. Train seven classifiers, each in a Pipeline with the same scaling
  5. Evaluate: confusion matrix, accuracy, precision, recall, F1, ROC AUC,
     and 5-fold cross-validation
  6. Threshold: trade precision for recall (missing cancer is the costly error)
  7. Best model: classification report and feature importances

Run:  python classification_models.py
Data: data/breast_cancer.csv (569 rows) - the Breast Cancer Wisconsin
      (Diagnostic) dataset from the UCI ML Repository, as shipped with
      scikit-learn (sklearn.datasets.load_breast_cancer).
"""

from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
from sklearn.model_selection import StratifiedKFold, cross_val_score, train_test_split
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

DATA = Path(__file__).parent / "data" / "breast_cancer.csv"
pd.set_option("display.width", 140)
pd.set_option("display.max_columns", 20)


def section(title):
    print(f"\n{'=' * 70}\n{title}\n{'=' * 70}")


# ---------------------------------------------------------------------------
# 1. Load
# ---------------------------------------------------------------------------
section("1. Load the data")
df = pd.read_csv(DATA)
print(f"Shape: {df.shape}  (30 numeric features + diagnosis)")
print(df.iloc[:5, [0, 1, 2, 3, -1]])
print(f"\nMissing values: {df.isna().sum().sum()}")
print("\nClass balance:")
print(df["diagnosis"].value_counts())
print("\nAverage of a few features by class (malignant tumours are bigger and more irregular):")
print(df.groupby("diagnosis")[["mean radius", "mean area", "mean concave points"]].mean().round(3))

X = df.drop(columns="diagnosis")
y = (df["diagnosis"] == "malignant").astype(int)  # 1 = malignant = the "positive" class we want to catch

# ---------------------------------------------------------------------------
# 2. Split
# ---------------------------------------------------------------------------
section("2. Train/test split (80/20, stratified)")
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)
print(f"train {len(X_train)} rows ({y_train.mean():.1%} malignant), "
      f"test {len(X_test)} rows ({y_test.mean():.1%} malignant)")

# ---------------------------------------------------------------------------
# 3. Logistic regression up close
# ---------------------------------------------------------------------------
section("3. Logistic regression: coefficients and probabilities")
logreg = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000))])
logreg.fit(X_train, y_train)
coefs = pd.Series(logreg.named_steps["model"].coef_[0], index=X.columns).sort_values()
print("Strongest pushes towards MALIGNANT (positive weights, per std dev):")
print(coefs.tail(5).round(2).to_string())
print("\nStrongest pushes towards BENIGN (negative weights):")
print(coefs.head(5).round(2).to_string())
proba = logreg.predict_proba(X_test)[:, 1]
print("\nFirst 8 test rows: P(malignant), predicted class, actual class")
print(pd.DataFrame({"P(malignant)": proba[:8].round(3),
                    "predicted": (proba[:8] >= 0.5).astype(int),
                    "actual": y_test.to_numpy()[:8]}).to_string(index=False))

# ---------------------------------------------------------------------------
# 4. Seven classifiers, same preprocessing
# ---------------------------------------------------------------------------
section("4. Train seven classifiers (each: StandardScaler -> model; two tree depths)")
models = {
    "Logistic regression": LogisticRegression(max_iter=5000),
    "KNN (k=5)": KNeighborsClassifier(n_neighbors=5),
    "SVM (linear)": SVC(kernel="linear", random_state=0),
    "Kernel SVM (rbf)": SVC(kernel="rbf", random_state=0),
    "Naive Bayes": GaussianNB(),
    "Decision tree": DecisionTreeClassifier(random_state=0),
    "Decision tree (depth 4)": DecisionTreeClassifier(max_depth=4, random_state=0),
    "Random forest": RandomForestClassifier(n_estimators=300, random_state=0),
}
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=0)
rows, fitted = [], {}
for name, model in models.items():
    pipe = Pipeline([("scale", StandardScaler()), ("model", model)])
    pipe.fit(X_train, y_train)
    fitted[name] = pipe
    pred = pipe.predict(X_test)
    # ROC AUC needs a score per row, not just 0/1. SVC has no probabilities by
    # default, but its decision_function (distance from the boundary) ranks rows just as well.
    if hasattr(pipe, "predict_proba"):
        score = pipe.predict_proba(X_test)[:, 1]
    else:
        score = pipe.decision_function(X_test)
    tn, fp, fn, tp = confusion_matrix(y_test, pred).ravel()
    rows.append({
        "model": name,
        "train acc": accuracy_score(y_train, pipe.predict(X_train)),
        "test acc": accuracy_score(y_test, pred),
        "CV acc": cross_val_score(pipe, X_train, y_train, cv=cv, scoring="accuracy").mean(),
        "precision": precision_score(y_test, pred),
        "recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC AUC": roc_auc_score(y_test, score),
        "FN": fn, "FP": fp,
    })

# ---------------------------------------------------------------------------
# 5. Compare
# ---------------------------------------------------------------------------
section("5. Results on the test set (114 rows, 42 malignant)")
results = pd.DataFrame(rows).sort_values(["test acc", "ROC AUC"], ascending=False)
print(results.to_string(index=False, float_format="%.3f"))
print("\nFN = malignant tumours the model called benign (the dangerous mistake)")
print("FP = benign tumours flagged as malignant (a scare + extra tests)")
baseline = max(y_test.mean(), 1 - y_test.mean())
print(f"Baseline 'always say benign' accuracy: {baseline:.3f}")

# ---------------------------------------------------------------------------
# 6. Moving the threshold
# ---------------------------------------------------------------------------
section("6. Logistic regression: moving the decision threshold")
print("predict() uses P >= 0.5. Lower the bar to catch more cancers (recall up),")
print("at the price of more false alarms (precision down).\n")
for t in [0.5, 0.3, 0.1]:
    pred_t = (proba >= t).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_test, pred_t).ravel()
    print(f"threshold {t:.1f}: recall {recall_score(y_test, pred_t):.3f}  "
          f"precision {precision_score(y_test, pred_t):.3f}  missed cancers (FN) {fn}  false alarms (FP) {fp}")

# ---------------------------------------------------------------------------
# 7. Best model up close
# ---------------------------------------------------------------------------
best = results.iloc[0]["model"]
section(f"7. Best model: {best}")
best_pred = fitted[best].predict(X_test)
print("Confusion matrix (rows = actual benign/malignant, cols = predicted):")
print(confusion_matrix(y_test, best_pred))
print()
print(classification_report(y_test, best_pred, target_names=["benign", "malignant"], digits=3))

forest = fitted["Random forest"].named_steps["model"]
imp = pd.Series(forest.feature_importances_, index=X.columns).sort_values(ascending=False)
print("Random forest: top 8 feature importances")
print(imp.head(8).round(3).to_string())
