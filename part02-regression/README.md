# Part 02: Regression

Predicting a **number** (a salary, a price, an insurance bill) from other columns.

| File | What it is |
|---|---|
| [data/salary_data.csv](data/salary_data.csv) | 30 rows: YearsExperience, Salary. Made-up practice data for simple linear regression |
| [data/position_salaries.csv](data/position_salaries.csv) | 10 rows: Position, Level, Salary. A curved (non-linear) practice set |
| [sample_regression.py](sample_regression.py) | Finished answer for the follow-along |
| [sample_output.txt](sample_output.txt) | What the follow-along prints |
| [simple_linear_regression.png](simple_linear_regression.png), [position_models.png](position_models.png) | Plots the follow-along makes |
| [regression_models.py](regression_models.py) | Bigger example: six models on real medical insurance data, with full evaluation |
| [output.txt](output.txt) | What the insurance script prints |
| [data/insurance.csv](data/insurance.csv) | 1,338 people: age, sex, bmi, children, smoker, region, charges. From [Machine-Learning-with-R-datasets](https://github.com/stedy/Machine-Learning-with-R-datasets) |

## The models in one table

| Model | Shape it can draw | Needs scaling? | Watch out for |
|---|---|---|---|
| Simple linear | Straight line `y = b0 + b1·x` | No | Only one feature |
| Multiple linear | Flat plane `y = b0 + b1·x1 + … + bn·xn` | No (but helps reading coefficients) | Dummy variable trap, correlated features |
| Polynomial | Curves, by adding `x², x³ …` columns | Helps | High degree overfits wildly |
| SVR | Smooth curve inside a "tube" of width ε | **Yes, X and y** | Outliers outside the tube are ignored-ish |
| Decision tree | Staircase (flat steps) | No | Overfits if depth isn't limited |
| Random forest | Smoother staircase (average of many trees) | No | Slower, less interpretable |

## Build it yourself, step by step

Two small datasets so you can see every number. Same workflow as Part 1: one step at a time, check, continue.

### Step 0: Set up

```bash
git clone https://github.com/krishlive247/ML-Course.git
cd ML-Course/part02-regression
pip install -r requirements.txt
```

Create `my_regression.ipynb` (one cell per step) or `my_regression.py` in this folder.

### Step 1: Import the libraries

```python
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

np.set_printoptions(precision=2, suppress=True)
```

✅ Check: no error.

### Step 2: Load the salary data

```python
dataset = pd.read_csv("data/salary_data.csv")
print(dataset.head())

X = dataset[["YearsExperience"]].to_numpy()  # double brackets -> 2D table, shape (30, 1)
y = dataset["Salary"].to_numpy()             # single brackets -> 1D, shape (30,)
print(X.shape, y.shape)
```

✅ Check: `(30, 1) (30,)`. scikit-learn always wants `X` as a 2D table, even with one column.

### Step 3: Split into training and test sets

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=0)
print(len(X_train), len(X_test))
```

✅ Check: 24 training rows, 6 test rows.

### Step 4: Fit a simple linear regression

```python
from sklearn.linear_model import LinearRegression

regressor = LinearRegression()
regressor.fit(X_train, y_train)          # finds the best b0 and b1 (least squares)
print("b0 (intercept):", regressor.intercept_)
print("b1 (slope):", regressor.coef_)
```

✅ Check: intercept about **25,913** and slope about **9,506**.
Read it as: *a fresher earns ~25.9k, and every extra year adds ~9.5k.*

"Least squares" means: choose the line that makes the sum of `(actual − predicted)²` over the training rows as small as possible.

### Step 5: Predict the test set and score it

```python
from sklearn.metrics import r2_score

y_pred = regressor.predict(X_test)
print(pd.DataFrame({"actual": y_test, "predicted": y_pred.round(0)}))
print("R2:", r2_score(y_test, y_pred))
print("12 years ->", regressor.predict([[12]]))   # note [[ ]]: one row, one column
```

✅ Check: R² about **0.985**, and 12 years predicts about **139,982**.

### Step 6: Plot it

```python
plt.scatter(X_train, y_train, color="red")
plt.plot(X_train, regressor.predict(X_train), color="blue")
plt.title("Salary vs Experience (Training set)")
plt.xlabel("Years of experience"); plt.ylabel("Salary")
plt.show()
```

Do it again with `X_test, y_test` in the scatter but **keep the same blue line**: the line was learned from training data only. Compare with [simple_linear_regression.png](simple_linear_regression.png).

### Step 7: Load the curved data

```python
dataset = pd.read_csv("data/position_salaries.csv")
X = dataset[["Level"]].to_numpy()   # skip the Position text: Level already encodes it
y = dataset["Salary"].to_numpy()
level = [[6.5]]                     # the question: what do we pay at level 6.5?
```

No train/test split here: only 10 rows, and the point is to see the **shape** each model draws.

### Step 8: Linear vs polynomial regression

```python
from sklearn.preprocessing import PolynomialFeatures

lin_reg = LinearRegression().fit(X, y)
print("Linear:", lin_reg.predict(level))

poly = PolynomialFeatures(degree=4)
X_poly = poly.fit_transform(X)          # columns: 1, x, x², x³, x⁴
poly_reg = LinearRegression().fit(X_poly, y)
print("Poly:", poly_reg.predict(poly.transform(level)))
```

✅ Check: linear says **~330k** (way off: the line can't bend), polynomial says **~159k**.
Try `degree=2`, `3`, `4` and watch the curve. Polynomial regression is still called *linear*: it's linear in the coefficients b0…b4, just with extra columns.

### Step 9: Support Vector Regression (SVR)

SVR has no built-in scaling, so scale **both** X and y, then undo the scaling on the answer.

```python
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

sc_X, sc_y = StandardScaler(), StandardScaler()
X_s = sc_X.fit_transform(X)
y_s = sc_y.fit_transform(y.reshape(-1, 1)).ravel()   # scaler wants 2D, SVR wants 1D

svr = SVR(kernel="rbf").fit(X_s, y_s)
pred = svr.predict(sc_X.transform(level))
print("SVR:", sc_y.inverse_transform(pred.reshape(-1, 1)))
```

✅ Check: about **170k**. Try it *without* scaling and see how bad it gets.
The CEO (level 10) sits outside SVR's tube, so the curve doesn't chase it.

### Step 10: Decision tree and random forest

```python
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor

tree = DecisionTreeRegressor(random_state=0).fit(X, y)
print("Tree:", tree.predict(level))

forest = RandomForestRegressor(n_estimators=100, random_state=0).fit(X, y)
print("Forest:", forest.predict(level))
```

✅ Check: tree **150,000** (exactly level 6's salary: a tree predicts the average of the leaf it lands in), forest about **158,300**.
No scaling needed: trees split on thresholds like "Level ≤ 6.5".

### Step 11: Plot all five on a fine grid

```python
grid = np.arange(1, 10, 0.01).reshape(-1, 1)
plt.scatter(X, y, color="red")
plt.plot(grid, tree.predict(grid), color="blue")   # swap in each model
plt.show()
```

Use a fine grid, not just the 10 points, or the tree's staircase will look like a straight line.
Compare with [position_models.png](position_models.png) and the finished [sample_regression.py](sample_regression.py).

## Bigger example: insurance charges

`python regression_models.py` predicts yearly medical charges for 1,338 people using all six models inside
scikit-learn Pipelines (preprocessing from Part 1 + model), and scores them on a held-out test set:

| Model | Test R² | MAE |
|---|---|---|
| Random forest | **0.877** | $2,475 |
| Polynomial (deg 2) | 0.867 | $2,730 |
| Decision tree (depth 4) | 0.864 | $2,698 |
| SVR (rbf) | 0.858 | $2,380 |
| Multiple linear | 0.784 | $4,181 |
| Decision tree (unlimited) | 0.707 | $3,304 |
| *Predict the mean* | *0* | *$9,593* |

What to notice:
1. **Smoking dominates.** Linear coefficient +$23,651; 67% of the forest's importance.
2. **Linear underfits** because the smoker effect *interacts* with BMI (obese smokers cost far more). Polynomial degree 2 adds `smoker × bmi` columns, which jumps R² from 0.78 to 0.87.
3. **The unlimited tree overfits:** train R² 0.998, test 0.707. Limiting depth to 4 fixes it.
4. **Cross-validation** (5 folds on the training set) gives a steadier estimate than one test split.

## Evaluating regression models

- **R²** = 1 − SS_res / SS_tot. Share of the variance explained. 1 is perfect, 0 is "no better than predicting the mean", negative is worse than that.
- **Adjusted R²** = 1 − (1 − R²)(n − 1)/(n − p − 1). Penalises extra features: adding a useless column raises R² a tiny bit but lowers adjusted R².
- **MAE**: average absolute error, in the target's units. Easy to explain.
- **RMSE**: square root of the mean squared error. Punishes big misses more than MAE.

## Quiz

1. In `Salary = 25,913 + 9,506 × Years`, what does each number mean?
2. Why does `regressor.predict(12)` fail but `regressor.predict([[12]])` works?
3. Why is polynomial regression still called *linear* regression?
4. Why must you scale y for SVR, but not for a decision tree?
5. The unlimited decision tree scores train R² 0.998 and test R² 0.707. What's happening, and name two fixes.
6. You add a column of random noise to a model. What happens to R² and adjusted R²?
7. What is the dummy variable trap, and how does `OneHotEncoder(drop="first")` avoid it?
8. A model has test R² of −0.2. What does that mean?

<details>
<summary>Answers</summary>

1. 25,913 is the predicted salary at 0 years (intercept). 9,506 is how much salary goes up per extra year (slope).
2. scikit-learn needs a 2D input: a list of rows, each a list of features. `[[12]]` is one row with one feature.
3. The model is still a weighted sum `b0 + b1·x + b2·x² + …`; it's linear in the coefficients b. We only added new columns.
4. SVR's kernel and its ε-tube work with distances and absolute sizes, so big raw numbers swamp it. Trees only ask "is x ≤ threshold?", which scaling doesn't change.
5. Overfitting: it memorised the training rows. Fixes: limit `max_depth` / raise `min_samples_leaf`, or average many trees (random forest).
6. R² stays the same or goes up slightly (it can never go down on training data). Adjusted R² usually goes down because of the extra-feature penalty.
7. With all k one-hot columns, any one is predictable from the others (they sum to 1), so linear regression can't find unique coefficients. Dropping one makes it the baseline; the remaining coefficients mean "difference from the baseline".
8. It's worse than always predicting the mean of the training target. Something is badly wrong (wrong model, leakage in reverse, a bug).

</details>
