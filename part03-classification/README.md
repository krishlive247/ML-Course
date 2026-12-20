# Part 03: Classification

Predicting a **category** (bought / didn't buy, malignant / benign) instead of a number.

| File | What it is |
|---|---|
| [data/ad_purchases.csv](data/ad_purchases.csv) | 400 rows: Age, EstimatedSalary, Purchased (0/1). Made-up practice data: did a social network user buy after seeing an ad? |
| [sample_classification.py](sample_classification.py) | Finished answer for the follow-along |
| [sample_output.txt](sample_output.txt) | What the follow-along prints |
| [logistic_regression_boundary.png](logistic_regression_boundary.png), [decision_boundaries.png](decision_boundaries.png) | Plots the follow-along makes |
| [classification_models.py](classification_models.py) | Bigger example: seven classifiers on real breast cancer data, with full evaluation |
| [output.txt](output.txt) | What the breast cancer script prints |
| [multiclass_classification.py](multiclass_classification.py) | Multiclass example: three wine cultivars, seven classifiers, 3×3 confusion matrix |
| [multiclass_output.txt](multiclass_output.txt), [multiclass_boundaries.png](multiclass_boundaries.png) | What the wine script prints and draws |
| [data/wine.csv](data/wine.csv) | 178 wines, 13 chemical measurements + cultivar (3 classes). The [UCI Wine](https://archive.ics.uci.edu/dataset/109/wine) dataset, as shipped with scikit-learn |
| [data/breast_cancer.csv](data/breast_cancer.csv) | 569 tumours, 30 measurements each + diagnosis. The [Breast Cancer Wisconsin (Diagnostic)](https://archive.ics.uci.edu/dataset/17/breast+cancer+wisconsin+diagnostic) dataset, as shipped with scikit-learn |

## The models in one table

| Model | Boundary it can draw | Needs scaling? | Gives probabilities? | Watch out for |
|---|---|---|---|---|
| Logistic regression | Straight line (plane) | Yes (helps the solver, makes weights comparable) | Yes | Can't bend unless you add features |
| K-nearest neighbours (KNN) | Any shape, follows the data | **Yes** (it measures distance) | Yes (share of neighbours) | Slow on big data; choose k; useless features hurt |
| SVM (linear) | Straight line with the widest margin | **Yes** | Not by default | Only straight boundaries |
| Kernel SVM (rbf) | Smooth curves | **Yes** | Not by default | Tune `C` and `gamma`; slow on >100k rows |
| Naive Bayes | Gentle curves | No (but harmless) | Yes (often over-confident) | Assumes features are independent |
| Decision tree | Boxes (axis-aligned steps) | No | Yes (share in the leaf) | Overfits if depth isn't limited |
| Random forest | Smoother boxes (vote of many trees) | No | Yes | Slower, harder to explain |

## Build it yourself, step by step

One small dataset with only two features, so you can **draw** what each model learns. Same workflow as Parts 1 and 2: one step at a time, check, continue.

### Step 0: Set up

```bash
git clone https://github.com/krishlive247/ML-Course.git
cd ML-Course/part03-classification
pip install -r requirements.txt
```

Create `my_classification.ipynb` (one cell per step) or `my_classification.py` in this folder.

### Step 1: Import the libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from matplotlib.colors import ListedColormap

np.set_printoptions(precision=3, suppress=True)
```

✅ Check: no error.

### Step 2: Load the data

```python
dataset = pd.read_csv("data/ad_purchases.csv")
print(dataset.head())

X = dataset[["Age", "EstimatedSalary"]].to_numpy()  # 2D: (400, 2)
y = dataset["Purchased"].to_numpy()                 # 1D: (400,), values 0 or 1
print(X.shape, y.shape, y.mean())
```

✅ Check: `(400, 2) (400,)` and about **0.445** (44.5% of people bought).

### Step 3: Split into training and test sets

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
print(len(X_train), len(X_test))
```

✅ Check: 300 training rows, 100 test rows.
`stratify=y` keeps the buyer share the same (~44.5%) in both sets. Always use it for classification.

### Step 4: Scale the features

```python
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
X_train_s = sc.fit_transform(X_train)   # learn mean/std from TRAIN only
X_test_s = sc.transform(X_test)         # reuse them on test
```

✅ Check: `X_train_s[:3]` is about `[[0.63, 1.55], [0.01, -1.54], [-1.38, -0.73]]`.
Why: Salary is in tens of thousands, Age in tens. Without scaling, distance-based models (KNN, SVM) would only "see" salary.

### Step 5: Fit logistic regression

```python
from sklearn.linear_model import LogisticRegression

classifier = LogisticRegression(random_state=0)
classifier.fit(X_train_s, y_train)
print(classifier.intercept_, classifier.coef_)
```

✅ Check: intercept about **−0.63**, weights about **[2.94, 1.12]**.
Read it as: both age and salary push towards buying, and age (per standard deviation) pushes about 2.6× harder.

How it works: it computes `z = b0 + b1·age + b2·salary`, then squashes z into a probability with the **sigmoid** `p = 1 / (1 + e^(−z))`. If `p ≥ 0.5` it predicts 1.

### Step 6: Predict one new person

```python
new_person = sc.transform([[30, 87000]])   # scale new data the same way!
print(classifier.predict_proba(new_person))  # [[P(0), P(1)]]
print(classifier.predict(new_person))
```

✅ Check: P(buy) about **0.06**, class **0**. A 30-year-old on 87k probably won't buy.

### Step 7: Confusion matrix and accuracy

```python
from sklearn.metrics import confusion_matrix, accuracy_score

y_pred = classifier.predict(X_test_s)
print(np.column_stack([y_pred, y_test])[:10])   # predicted vs actual, side by side
print(confusion_matrix(y_test, y_pred))
print(accuracy_score(y_test, y_pred))
```

✅ Check: `[[48 7] [7 38]]` and accuracy **0.86**.

|  | predicted 0 | predicted 1 |
|---|---|---|
| **actual 0** | TN = 48 (correctly "won't buy") | FP = 7 (said buy, didn't) |
| **actual 1** | FN = 7 (said won't, did buy) | TP = 38 (correctly "buys") |

Accuracy = (TN + TP) / total = (48 + 38) / 100 = 0.86.

### Step 8: Plot the decision boundary

```python
age_grid, sal_grid = np.meshgrid(np.arange(15, 65, 0.25), np.arange(10_000, 155_000, 500))
grid = np.column_stack([age_grid.ravel(), sal_grid.ravel()])

def plot_boundary(model, title):
    zz = model.predict(sc.transform(grid)).reshape(age_grid.shape)
    plt.contourf(age_grid, sal_grid, zz, alpha=0.8, cmap=ListedColormap(["#f4c7c3", "#c6e2c6"]))
    plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap=ListedColormap(["#c0392b", "#1e8449"]), s=14)
    plt.title(title); plt.xlabel("Age"); plt.ylabel("Estimated salary")
    plt.show()

plot_boundary(classifier, "Logistic regression (test set)")
```

Every point of a fine grid is coloured by what the model predicts there. Logistic regression's boundary is a **straight line**. Compare with [logistic_regression_boundary.png](logistic_regression_boundary.png). Notice the green dots it gets wrong in the top middle: rich people in their late 30s buy too, and a straight line can't bend to catch them.

### Steps 9 to 14: Six more classifiers

The recipe never changes: **create → fit on scaled train → predict test → confusion matrix → plot**. Only the first line changes.

```python
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier

models = {
    "KNN (k=5)":        KNeighborsClassifier(n_neighbors=5, metric="minkowski", p=2),  # step 9
    "SVM (linear)":     SVC(kernel="linear", random_state=0),                          # step 10
    "Kernel SVM (rbf)": SVC(kernel="rbf", random_state=0),                             # step 11
    "Naive Bayes":      GaussianNB(),                                                  # step 12
    "Decision tree":    DecisionTreeClassifier(criterion="entropy", random_state=0),   # step 13
    "Random forest":    RandomForestClassifier(n_estimators=10, criterion="entropy", random_state=0),  # step 14
}
for name, model in models.items():
    model.fit(X_train_s, y_train)
    y_pred = model.predict(X_test_s)
    print(name, accuracy_score(y_test, y_pred))
    print(confusion_matrix(y_test, y_pred))
    plot_boundary(model, name)
```

Try them one at a time first (one cell each), then the loop.

✅ Check (test accuracy): kernel SVM **0.90**, logistic 0.86, linear SVM 0.85, naive Bayes 0.84, random forest 0.84, KNN 0.83, decision tree 0.83.

Also print `model.score(X_train_s, y_train)` for the tree: about **0.997** on train vs 0.83 on test. That gap is overfitting, same as Part 2.

### Step 15: Compare all the boundaries

Put all seven plots side by side (`plt.subplots(2, 4)`) and compare with [decision_boundaries.png](decision_boundaries.png):

- **Straight lines:** logistic regression, linear SVM.
- **Smooth curves:** kernel SVM (bends around the rich 35-45 year olds, so it wins here), naive Bayes.
- **Ragged / boxy:** KNN follows local neighbourhoods; the tree and forest carve rectangles, with little islands around single points (overfitting).

## Bigger example: breast cancer diagnosis

[classification_models.py](classification_models.py) runs all seven classifiers on real data: 569 tumours, 30 measurements each (radius, texture, concavity …), 37% malignant. Each model sits in a `Pipeline(StandardScaler → model)`, scored on a stratified 20% test set (114 tumours, 42 malignant) and with 5-fold cross-validation. Full output: [output.txt](output.txt).

| Model | Train acc | Test acc | CV acc | Precision | Recall | F1 | ROC AUC | Missed cancers (FN) |
|---|---|---|---|---|---|---|---|---|
| **Kernel SVM (rbf)** | 0.987 | **0.974** | 0.971 | 1.000 | 0.929 | 0.963 | 0.995 | 3 |
| Logistic regression | 0.987 | 0.965 | **0.978** | 0.975 | 0.929 | 0.951 | **0.996** | 3 |
| Random forest | 1.000 | 0.965 | 0.958 | 1.000 | 0.905 | 0.950 | 0.995 | 4 |
| SVM (linear) | 0.989 | 0.965 | 0.963 | 1.000 | 0.905 | 0.950 | 0.991 | 4 |
| KNN (k=5) | 0.978 | 0.956 | 0.965 | 0.974 | 0.905 | 0.938 | 0.982 | 4 |
| Decision tree (unlimited) | 1.000 | 0.930 | 0.925 | 0.905 | 0.905 | 0.905 | 0.925 | 4 |
| Decision tree (depth 4) | 0.982 | 0.930 | 0.925 | 0.947 | 0.857 | 0.900 | 0.924 | 6 |
| Naive Bayes | 0.945 | 0.921 | 0.936 | 0.923 | 0.857 | 0.889 | 0.989 | 6 |

What to notice:

- "Always say benign" already scores 63% accuracy, so accuracy alone flatters. Look at **recall** for malignant: how many cancers did we catch?
- Moving logistic regression's threshold from 0.5 to 0.3 cuts missed cancers from **3 to 1** with the same single false alarm. At 0.1 it adds 4 more false alarms for no extra catches.
- Random forest importances: worst perimeter, worst radius, mean/worst concave points, worst area. Size and irregular shape give malignancy away.
- On real, many-feature data the simple linear models are almost as good as anything else. Kernel SVM and logistic regression trade first place depending on the metric.

## Multiclass classification: three wine cultivars

Everything so far had **two** classes. Many problems have more: which of 3 grape growers made this wine, which digit 0-9 is in this image, which of 5 product categories fits this text. [multiclass_classification.py](multiclass_classification.py) uses the UCI Wine data: 178 wines, 13 chemical measurements, 3 cultivars (59 / 71 / 48 wines). Full output: [multiclass_output.txt](multiclass_output.txt).

Good news: **every classifier in scikit-learn already handles 3+ classes**. Your code barely changes. Follow along in the same notebook:

### Step 16: Load the wine data

```python
wine = pd.read_csv("data/wine.csv")
X = wine.drop(columns="cultivar")
y = wine["cultivar"]                 # text labels are fine, no need to encode them
print(y.value_counts())

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.25, random_state=0, stratify=y
)
```

✅ Check: cultivar_2 71, cultivar_1 59, cultivar_3 48; 133 train rows, 45 test rows.

### Step 17: Softmax logistic regression

```python
from sklearn.pipeline import Pipeline

softmax = Pipeline([("scale", StandardScaler()), ("model", LogisticRegression(max_iter=5000))])
softmax.fit(X_train, y_train)
print(softmax.named_steps["model"].coef_.shape)   # (3, 13): one set of weights PER CLASS
print(softmax.predict_proba(X_test)[:5].round(3))  # 3 columns, each row sums to 1
```

✅ Check: shape `(3, 13)`. The second test wine gets about `[0.867, 0.132, 0.001]`, so it predicts cultivar_1.

How it works: one score `z_k` per class, then **softmax** `p_k = e^(z_k) / (e^(z_1) + e^(z_2) + e^(z_3))` turns the three scores into three probabilities that add up to 1. The biggest one wins. With two classes, softmax is exactly the sigmoid from Step 5.

### Step 18: One-vs-rest, the other way to do it

```python
from sklearn.multiclass import OneVsRestClassifier

ovr = Pipeline([("scale", StandardScaler()),
                ("model", OneVsRestClassifier(LogisticRegression(max_iter=5000)))])
ovr.fit(X_train, y_train)
print(len(ovr.named_steps["model"].estimators_))   # 3 separate yes/no models
```

✅ Check: 3 models ("cultivar_1 vs rest", "cultivar_2 vs rest", "cultivar_3 vs rest"). Both approaches score 1.000 test accuracy here. SVC uses a third strategy internally, **one-vs-one**: one model per *pair* of classes (3 pairs here; 45 pairs for 10 classes) and a vote.

### Step 19: All seven classifiers, unchanged

Reuse the `models` loop from Steps 9-14 on the wine data (wrap each in a Pipeline with `StandardScaler`). For multiclass F1 pass `average="macro"`:

```python
from sklearn.metrics import f1_score
print(f1_score(y_test, y_pred, average="macro"))
```

| Model | Train acc | Test acc | CV acc | Macro F1 | Errors (of 45) |
|---|---|---|---|---|---|
| Logistic regression | 1.000 | **1.000** | 0.963 | 1.000 | 0 |
| Kernel SVM (rbf) | 1.000 | **1.000** | 0.963 | 1.000 | 0 |
| Random forest | 1.000 | **1.000** | 0.962 | 1.000 | 0 |
| SVM (linear) | 1.000 | 0.978 | 0.948 | 0.980 | 1 |
| Naive Bayes | 0.977 | 0.956 | 0.955 | 0.957 | 2 |
| KNN (k=5) | 0.977 | 0.933 | 0.955 | 0.933 | 3 |
| Decision tree | 1.000 | 0.889 | 0.933 | 0.893 | 5 |

The test set is only 45 wines, so 1 mistake = 2.2 points. Cross-validation (0.93 to 0.96) is the fairer comparison: real but small differences.

### Step 20: Read a 3×3 confusion matrix

```python
print(confusion_matrix(y_test, y_pred))
print(classification_report(y_test, y_pred, digits=3))
```

The decision tree's matrix (rows = actual, columns = predicted):

|  | pred cultivar_1 | pred cultivar_2 | pred cultivar_3 |
|---|---|---|---|
| **actual cultivar_1** | **12** | 3 | 0 |
| **actual cultivar_2** | 1 | **17** | 0 |
| **actual cultivar_3** | 1 | 0 | **11** |

- The **diagonal** is correct (12 + 17 + 11 = 40 of 45 → accuracy 0.889).
- Off-diagonal cells say *which* classes get confused: mostly cultivar_1 called cultivar_2.
- Precision and recall are now **per class**: recall of cultivar_1 = 12 / 15 = 0.800; precision of cultivar_1 = 12 / 14 = 0.857.
- **Macro average** = plain mean over classes (each class counts the same; use it when small classes matter). **Weighted average** = weighted by class size.

### Step 21: Draw three regions

Using only two features (flavanoids and proline), the plane splits into **three** coloured regions. Compare with [multiclass_boundaries.png](multiclass_boundaries.png): logistic regression draws straight borders meeting at a point, kernel SVM draws curved ones, KNN and the forest draw ragged or boxy ones.

```mermaid
flowchart TD
    A["Wine: 13 measurements"] --> S{"How do we get 3 classes?"}
    S -- "Softmax (LogisticRegression default)" --> SM["One score per class: z1, z2, z3"]
    SM --> SP["softmax: p_k = e^z_k / sum of e^z<br/>e.g. 0.867, 0.132, 0.001"]
    S -- "One-vs-rest" --> O1["Model 1: cultivar_1 or not?"]
    S -- "One-vs-rest" --> O2["Model 2: cultivar_2 or not?"]
    S -- "One-vs-rest" --> O3["Model 3: cultivar_3 or not?"]
    O1 --> OM["Most confident 'yes' wins"]
    O2 --> OM
    O3 --> OM
    S -- "One-vs-one (SVC)" --> P1["1 vs 2"]
    S -- "One-vs-one (SVC)" --> P2["1 vs 3"]
    S -- "One-vs-one (SVC)" --> P3["2 vs 3"]
    P1 --> V["Each pair votes; most votes wins"]
    P2 --> V
    P3 --> V
    S -- "Natively (KNN, naive Bayes, trees, forest)" --> N["Majority class among neighbours / in the leaf,<br/>or largest posterior"]
    SP --> R["Predicted cultivar"]
    OM --> R
    V --> R
    N --> R
```

## Evaluating classification models

| Metric | Formula | Question it answers |
|---|---|---|
| Accuracy | (TP + TN) / all | What share did we get right? Misleading when classes are unbalanced |
| Precision | TP / (TP + FP) | When we say "positive", how often are we right? |
| Recall (sensitivity) | TP / (TP + FN) | Of all real positives, how many did we catch? |
| F1 | 2·P·R / (P + R) | One number balancing precision and recall |
| ROC AUC | area under the ROC curve | How well does the score *rank* positives above negatives, across every threshold? 0.5 = coin flip, 1 = perfect |

Which error is worse depends on the problem: in cancer screening a **missed cancer (FN)** is far worse than a false alarm, so you favour recall. In spam filtering, losing a real email (FP) is worse, so you favour precision.

## Model diagrams

GitHub draws these automatically.

### Which classifier should I try?

```mermaid
flowchart TD
    A["Need to predict a category"] --> B{"Need to explain the decision?"}
    B -- Yes --> C{"Linear boundary is enough?"}
    C -- Yes --> D["Logistic regression: read the weights"]
    C -- No --> E["Decision tree with limited depth"]
    B -- "No, want accuracy" --> F{"How many rows?"}
    F -- "Small to medium" --> G["Kernel SVM or KNN (scale first!)"]
    F -- "Large, or many mixed features" --> H["Random forest"]
    A --> I["Text or very fast baseline"] --> J["Naive Bayes"]
    D --> K["Compare on the test set with recall, precision and cross-validation"]
    E --> K
    G --> K
    H --> K
    J --> K
```

### 1. Logistic regression

```mermaid
flowchart LR
    A["Age, Salary (scaled)"] --> B["z = b0 + b1·age + b2·salary<br/>= −0.63 + 2.94·age + 1.12·salary"]
    B --> C["Sigmoid: p = 1 / (1 + e^−z)"]
    C --> D{"p ≥ 0.5?"}
    D -- Yes --> E["Predict 1: buys"]
    D -- No --> F["Predict 0: doesn't buy"]
```

Training picks b0, b1, b2 to maximise the likelihood of the training labels (equivalently, minimise **log loss**). Lowering the 0.5 threshold catches more positives at the cost of more false alarms.

### 2. K-nearest neighbours (KNN)

```mermaid
flowchart TD
    A["New point"] --> B["Measure the distance to every training point<br/>(Euclidean, on scaled features)"]
    B --> C["Take the k = 5 closest"]
    C --> D["Count their classes, e.g. 4 bought, 1 didn't"]
    D --> E["Majority vote: predict 'bought' (P = 0.8)"]
```

There is no real training: KNN just stores the data ("lazy learner"). Small k = jagged boundary (overfit), big k = smooth (underfit).

### 3. Support vector machine (linear)

```mermaid
flowchart TD
    A["Two classes of points"] --> B["Many straight lines could separate them"]
    B --> C["Pick the line with the widest margin<br/>(street between the classes)"]
    C --> D["Only the points on the edge of the street matter:<br/>the support vectors"]
    D --> E["C sets the trade-off:<br/>big C = narrow street, few mistakes allowed<br/>small C = wide street, some mistakes allowed"]
    E --> F["Predict by which side of the line a point falls"]
```

### 4. Kernel SVM

```mermaid
flowchart LR
    A["Data not separable by a straight line"] --> B["Kernel trick: compare points by similarity<br/>rbf: K(x, l) = exp(−gamma·‖x − l‖²)"]
    B --> C["Acts like mapping points into a higher dimension<br/>(without ever computing it)"]
    C --> D["Find the widest-margin flat boundary there"]
    D --> E["Back in the original 2D plot it looks curved"]
```

Kernels: `linear`, `poly`, `rbf` (default, Gaussian), `sigmoid`. `gamma` controls how far one point's influence reaches: big gamma = wiggly boundary.

### 5. Naive Bayes

```mermaid
flowchart TD
    A["New person: age 40, salary 120k"] --> B["Prior: P(buy) = share of buyers in training, 0.44"]
    A --> C["Likelihood: P(age 40, salary 120k | buy)<br/>= P(age 40 | buy) × P(salary 120k | buy)<br/>(the 'naive' independence assumption)"]
    B --> D["Bayes: P(buy | data) ∝ prior × likelihood"]
    C --> D
    D --> E["Do the same for 'doesn't buy'"]
    E --> F["Predict the class with the larger posterior"]
```

Bayes' theorem: `P(A|B) = P(B|A)·P(A) / P(B)`. `GaussianNB` assumes each feature follows a bell curve within each class.

### 6. Decision tree

A tree limited to depth 3, trained on ad_purchases.csv (unscaled, simplified). Each leaf shows *[didn't buy, bought]* training counts:

```mermaid
flowchart TD
    R{"Age ≤ 45.5?"} -- Yes --> A{"Age ≤ 33.5?"}
    R -- No --> B{"Salary ≤ 98,500?"}
    A -- Yes --> L1["Doesn't buy [102, 3]"]
    A -- No --> C{"Salary ≤ 117,500?"}
    C -- Yes --> L2["Doesn't buy [49, 9]"]
    C -- No --> L3["Buys [3, 20]"]
    B -- Yes --> L4["Buys [13, 60]"]
    B -- No --> L5["Buys [0, 41]"]
```

Each split is chosen to make the children as **pure** as possible, measured by Gini impurity (default) or entropy / information gain (`criterion="entropy"`).

### 7. Random forest

```mermaid
flowchart TD
    D["Training data"] --> S1["Bootstrap sample 1<br/>+ random subset of features at each split"]
    D --> S2["Bootstrap sample 2"]
    D --> S3["..."]
    D --> SN["Bootstrap sample N"]
    S1 --> T1["Tree 1: buys"]
    S2 --> T2["Tree 2: doesn't buy"]
    S3 --> T3["..."]
    SN --> TN["Tree N: buys"]
    T1 --> V["Majority vote"]
    T2 --> V
    T3 --> V
    TN --> V
    V --> P["Final class + share of votes as probability"]
```

### Evaluating a classifier

```mermaid
flowchart LR
    A["Test set: actual class"] --> CM["Confusion matrix<br/>TN FP<br/>FN TP"]
    B["Model: predicted class"] --> CM
    CM --> M1["Accuracy = (TP+TN) / all"]
    CM --> M2["Precision = TP / (TP+FP)"]
    CM --> M3["Recall = TP / (TP+FN)"]
    M2 --> M4["F1 = 2PR / (P+R)"]
    M3 --> M4
    S["Model: probability or score"] --> R["ROC curve over every threshold → AUC"]
```

## Quiz

1. Why can't we just use linear regression and round the answer to 0 or 1?
2. Logistic regression gives P(buy) = 0.06 for a 30-year-old on 87k. What does `predict` return, and how would you make it say "buy" more easily?
3. Why does KNN need feature scaling, but a decision tree doesn't?
4. In the confusion matrix `[[48 7] [7 38]]`, what are TN, FP, FN and TP, and what is the accuracy?
5. A cancer test model has 99% accuracy on a population where 1% have cancer. Why might it be useless? Which metric would expose it?
6. What does the "kernel trick" let an SVM do?
7. Why is naive Bayes called "naive"?
8. The unlimited decision tree scores 0.997 train accuracy and 0.83 test accuracy on the ad data. What is happening, and how does a random forest help?
9. For cancer screening, would you rather raise recall or precision? What do you change in logistic regression to do it?
10. Kernel SVM won on the ad data (0.90 vs 0.86 for logistic). Why?
11. With 4 classes, how many binary models does one-vs-rest train? How many does one-vs-one train?
12. In the wine tree's confusion matrix, row "actual cultivar_1" is `[12, 3, 0]`. What is cultivar_1's recall, and what mistake does the model make?
13. Softmax gives a wine `[0.45, 0.40, 0.15]`. What is predicted, and why might you not trust it much?

<details>
<summary>Answers</summary>

1. Linear regression's output isn't bounded (it can say −0.3 or 1.4), it's pulled around by extreme points, and it gives no proper probability. Logistic regression squashes the line through a sigmoid into 0 to 1.
2. `0` (doesn't buy), because 0.06 < 0.5. Use `predict_proba` and a lower threshold, e.g. `(proba >= 0.3)`.
3. KNN measures distances, so a feature in the tens of thousands (salary) would drown out one in the tens (age). A tree only asks "is x ≤ threshold?", which gives the same splits whatever the scale.
4. TN = 48, FP = 7, FN = 7, TP = 38. Accuracy = (48 + 38) / 100 = 0.86.
5. A model that always says "no cancer" scores 99% and catches nobody. Recall (TP / (TP + FN)) would be 0. Precision, F1 and ROC AUC also expose it.
6. Draw curved boundaries: it compares points with a similarity function (e.g. rbf), which acts like mapping them into a higher-dimensional space where a flat boundary works, without ever computing that space.
7. It assumes every feature is independent of the others given the class (e.g. age and salary unrelated among buyers), which is rarely true. It often works anyway.
8. Overfitting: it grew until each leaf held one point and memorised noise (the little islands in the plot). A forest averages many trees trained on different random samples and features, so the individual mistakes cancel out. Also limit `max_depth` / raise `min_samples_leaf`.
9. Recall: a missed cancer is far worse than a false alarm. Lower the decision threshold (e.g. 0.5 → 0.3); in the script that cut missed cancers from 3 to 1.
10. The true pattern is curved: rich people in their late 30s buy too, not only older people. A straight line can't bend around that group; the rbf kernel can.
11. One-vs-rest: 4 (one per class). One-vs-one: 4 × 3 / 2 = 6 (one per pair of classes).
12. Recall = 12 / (12 + 3 + 0) = 0.80. It calls 3 of the 15 cultivar_1 wines cultivar_2.
13. Class 1 (highest probability), but it is a close call with class 2 (0.45 vs 0.40). Low top probability means low confidence; you might flag such rows for a human, or look at more features.

</details>
