"""
Part 1 follow-along: data preprocessing on a tiny sample (data/sample_data.csv).
Build this yourself step by step using the guide in README.md; this file is the finished answer.

Run:  python sample_preprocessing.py
"""

# Step 1: Import the libraries
import numpy as np
import pandas as pd

np.set_printoptions(precision=2, suppress=True)  # tidier printing

# Step 2: Load the dataset and split it into features (X) and target (y)
dataset = pd.read_csv("data/sample_data.csv")
print(dataset)
print("\nMissing values per column:\n", dataset.isna().sum())

X = dataset.iloc[:, :-1].to_numpy(dtype=object)  # Country, Age, Salary
y = dataset.iloc[:, -1].to_numpy(dtype=object)   # Purchased
print("\nX:\n", X)
print("y:", y)

# Step 3: Split into training and test sets (before anything learns from the data)
from sklearn.model_selection import train_test_split

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=1)
print("\nX_train:\n", X_train)
print("X_test:\n", X_test)
print("y_train:", y_train)
print("y_test:", y_test)

# Step 4: Fill missing values in Age and Salary (columns 1 and 2) with the training mean
from sklearn.impute import SimpleImputer

imputer = SimpleImputer(missing_values=np.nan, strategy="mean")
X_train[:, 1:3] = imputer.fit_transform(X_train[:, 1:3])
X_test[:, 1:3] = imputer.transform(X_test[:, 1:3])
print("\nMeans learned from training set (Age, Salary):", imputer.statistics_)
print("X_train after imputing:\n", X_train)

# Step 5a: One-hot encode Country (column 0)
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder

ct = ColumnTransformer(
    transformers=[("encoder", OneHotEncoder(handle_unknown="ignore"), [0])],
    remainder="passthrough",
)
X_train = np.array(ct.fit_transform(X_train), dtype=float)
X_test = np.array(ct.transform(X_test), dtype=float)
print("\nColumns:", list(ct.get_feature_names_out()))
print("X_train after encoding:\n", X_train)

# Step 5b: Encode the target Yes/No as 1/0
from sklearn.preprocessing import LabelEncoder

le = LabelEncoder()
y_train = le.fit_transform(y_train)
y_test = le.transform(y_test)
print("\nClasses:", list(le.classes_), "-> y_train:", y_train, "y_test:", y_test)

# Step 6: Scale Age and Salary (the last 2 columns); leave the 0/1 country columns alone
from sklearn.preprocessing import StandardScaler

sc = StandardScaler()
X_train[:, 3:] = sc.fit_transform(X_train[:, 3:])
X_test[:, 3:] = sc.transform(X_test[:, 3:])
print("\nX_train after scaling:\n", X_train)
print("X_test after scaling:\n", X_test)
