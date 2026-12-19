# Part 01: Data Preprocessing

Turning a raw, messy table into clean numbers a model can learn from.

| File | What it is |
|---|---|
| [data/sample_data.csv](data/sample_data.csv) | Tiny 10-row sample (Country, Age, Salary, Purchased) for the follow-along |
| [sample_preprocessing.py](sample_preprocessing.py) | Finished answer for the follow-along |
| [sample_output.txt](sample_output.txt) | What the follow-along prints |
| [data_preprocessing.py](data_preprocessing.py) | Bigger example on the Titanic dataset, including a Pipeline |
| [output.txt](output.txt) | What the Titanic script prints |
| [data/titanic.csv](data/titanic.csv) | Titanic dataset (891 passengers), from [seaborn-data](https://github.com/mwaskom/seaborn-data) |

## Build it yourself, step by step

Use the 10-row [sample_data.csv](data/sample_data.csv) so you can see every value change.
It has one missing Age and one missing Salary, a text column (Country) and a Yes/No target (Purchased).

```
Country,Age,Salary,Purchased
India,44,72000,No
Germany,27,48000,Yes
USA,30,54000,No
Germany,38,61000,No
USA,40,,Yes
India,35,58000,Yes
Germany,,52000,No
India,48,79000,Yes
USA,50,83000,No
India,37,67000,Yes
```

### Step 0: Set up

```bash
git clone https://github.com/krishlive247/ML-Course.git
cd ML-Course/part01-data-preprocessing
pip install -r requirements.txt
```

Create a new file `my_preprocessing.py` in this folder (or a Jupyter notebook / Google Colab cell per step).
Add each step below to the end of the file and run `python my_preprocessing.py` after each one.

### Step 1: Import the libraries

```python
import numpy as np
import pandas as pd

np.set_printoptions(precision=2, suppress=True)  # tidier printing
```

✅ Check: running the file prints nothing and gives no error.

### Step 2: Load the data and separate features from target

```python
dataset = pd.read_csv("data/sample_data.csv")
print(dataset)
print(dataset.isna().sum())

X = dataset.iloc[:, :-1].to_numpy(dtype=object)  # all columns except the last: Country, Age, Salary
y = dataset.iloc[:, -1].to_numpy(dtype=object)   # last column: Purchased
print(X)
print(y)
```

✅ Check: Age and Salary each show **1** missing value, and `X` has `nan` in two places.

### Step 3: Split into training and test sets

Do this **before** filling gaps or scaling, so nothing is learned from the test rows (that would be *data leakage*).

```python
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
print(X_train)
print(X_test)
```

✅ Check: 8 training rows and 2 test rows. `X_test` is the USA (30) and India (37) rows.
`random_state=1` makes the shuffle the same every run.

### Step 4: Fill in missing values

Replace each `nan` in Age and Salary (columns 1 and 2) with that column's **training** mean.

```python
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(missing_values=np.nan, strategy="mean")
X_train[:, 1:3] = imputer.fit_transform(X_train[:, 1:3])  # learn the means AND fill train
X_test[:, 1:3] = imputer.transform(X_test[:, 1:3])        # only fill test, using train's means
print(imputer.statistics_)
print(X_train)
```

✅ Check: the learned means are about **40.29** (Age) and **64714.29** (Salary), and there's no `nan` left.

### Step 5a: Encode the Country column (one-hot)

Turn Country (column 0) into three 0/1 columns, so the model doesn't think India > Germany.

```python
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

ct = ColumnTransformer(
    transformers=[("encoder", OneHotEncoder(handle_unknown="ignore"), [0])],
    remainder="passthrough",  # keep Age and Salary as they are
)
X_train = np.array(ct.fit_transform(X_train), dtype=float)
X_test = np.array(ct.transform(X_test), dtype=float)
print(ct.get_feature_names_out())
print(X_train)
```

✅ Check: 5 columns now, in the order Germany, India, USA, Age, Salary. The first row is `[1. 0. 0. 40.29 52000.]`.

### Step 5b: Encode the target (Yes/No to 1/0)

```python
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y_train = le.fit_transform(y_train)
y_test = le.transform(y_test)
print(le.classes_, y_train, y_test)
```

✅ Check: `y_train` is `[0 1 0 0 1 1 0 1]` and `y_test` is `[0 1]` (No = 0, Yes = 1).

### Step 6: Feature scaling

Standardise Age and Salary (the last two columns) so they're on the same scale. Leave the 0/1 country columns alone.

```python
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
X_train[:, 3:] = sc.fit_transform(X_train[:, 3:])  # learn mean/std from train and scale it
X_test[:, 3:] = sc.transform(X_test[:, 3:])        # scale test with train's mean/std
print(X_train)
print(X_test)
```

✅ Check: Age and Salary are now small numbers around 0 (roughly -2 to 2).
`X_test` should be `[[0. 0. 1. -1.5 -0.92] [0. 1. 0. -0.48 0.2]]`.

Done! `X_train`, `X_test`, `y_train`, `y_test` are ready for a model.
Compare your file with [sample_preprocessing.py](sample_preprocessing.py) and your output with [sample_output.txt](sample_output.txt).

### Next: try it on real data

Run the Titanic example with `python data_preprocessing.py`. It does the same steps on 891 passengers,
uses the median instead of the mean, and then shows the whole thing as a scikit-learn `Pipeline`.
Challenge: before reading it, try to write it yourself with what you just built.

## Titanic example: the four steps

1. **Train/test split first.** Hold out 20% (stratified, so both sets have ~38% survivors).
   Everything you *learn* from data (means, category lists, scales) is fitted on the training set only.
2. **Missing values.** `age` is missing for 177 rows (~20%), filled with the training median (28.5).
   `embarked` is missing for 2 rows, filled with the most frequent port (`S`).
3. **Categorical encoding.** One-hot encoding turns `pclass`, `sex`, `embarked` into 0/1 columns,
   so the model doesn't read a fake order into categories. `sex` becomes a single `sex_male` column.
4. **Feature scaling.** Standardisation `z = (x - mean) / std` puts `age`, `fare`, `sibsp`, `parch`
   on the same scale. Before: `fare` ran 0 to 512 while `sibsp` ran 0 to 8.

Result: 7 raw columns become 11 clean numeric features. A plain logistic regression on them
scores **0.804** test accuracy vs a **0.615** "everyone died" baseline.

## Quiz

1. Why do we split into train and test *before* imputing or scaling?
2. `age` is missing for 20% of rows. Why use the median rather than the mean?
3. Why one-hot encode `embarked` (C/Q/S) instead of mapping it to 0/1/2?
4. After scaling, the training means are exactly 0 but the test means are not. Is that a bug?
5. Why do we call `fit_transform` on the training set but only `transform` on the test set?
6. Which of these models care about feature scaling: k-nearest neighbours, decision tree, logistic regression?

<details>
<summary>Answers</summary>

1. To avoid **data leakage**: if the test set's values shape the median or scaler, the model indirectly
   "sees" the test set and the score is over-optimistic.
2. The median isn't pulled by outliers (and age is right-skewed), so it's a more typical value.
3. 0/1/2 implies an order and distance (Q is "between" C and S) that doesn't exist. One-hot gives each port its own independent column.
4. No. The scaler uses the **training** mean and std, so test data lands close to, not exactly at, 0/1. That's correct.
5. `fit` learns the parameters (median, categories, mean/std) and must only see training data; `transform` applies those same parameters to new data.
6. k-NN (distance-based) and logistic regression (gradient-based, regularised) do. Decision trees don't: they split on thresholds, which scaling doesn't change.

</details>
