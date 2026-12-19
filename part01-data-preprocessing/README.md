# Part 01: Data Preprocessing

Turning a raw, messy table into clean numbers a model can learn from, using the
[Titanic dataset](data/titanic.csv) (891 passengers; target: `survived`).

| File | What it is |
|---|---|
| [data_preprocessing.py](data_preprocessing.py) | The full walkthrough: split, impute, encode, scale, then the same as a Pipeline |
| [output.txt](output.txt) | What the script prints |
| [data/titanic.csv](data/titanic.csv) | Dataset, from [seaborn-data](https://github.com/mwaskom/seaborn-data) |

Run it:

```bash
pip install -r requirements.txt
python data_preprocessing.py
```

## The four steps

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
