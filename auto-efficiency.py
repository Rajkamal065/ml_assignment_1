import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import *

np.random.seed(42)

# Reading the data
url = 'https://archive.ics.uci.edu/ml/machine-learning-databases/auto-mpg/auto-mpg.data'
data = pd.read_csv(url, delim_whitespace=True, header=None,
                 names=["mpg", "cylinders", "displacement", "horsepower", "weight",
                        "acceleration", "model year", "origin", "car name"])


data = data.drop(columns=["car name"])
# Handle missing values in horsepower
data["horsepower"] = pd.to_numeric(data["horsepower"], errors="coerce")

# Drop rows with NaN
data = data.dropna().reset_index(drop=True)
X = data.drop(columns=["mpg"])
y = data["mpg"]
split = int(0.7 * len(X))
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]
tree = DecisionTree(criterion="mse", max_depth=5)  # mse for regression
tree.fit(X_train, y_train)
y_hat = tree.predict(X_test)

print("Custom Tree RMSE:", rmse(y_hat, y_test))
print("Custom Tree MAE:", mae(y_hat, y_test))
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import mean_squared_error, mean_absolute_error

sk_tree = DecisionTreeRegressor(criterion="squared_error", max_depth=5, random_state=42)
sk_tree.fit(X_train, y_train)
y_hat_sk = sk_tree.predict(X_test)

rmse = np.sqrt(mean_squared_error(y_test, y_hat_sk))
mae = mean_absolute_error(y_test, y_hat_sk)

print("Sklearn Tree RMSE:", rmse)
print("Sklearn Tree MAE:", mae)


# Compare the performance of your model with the decision tree module from scikit learn