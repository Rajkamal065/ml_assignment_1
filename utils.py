import pandas as pd
import numpy as np
import math


def check_ifreal(y: pd.Series) -> bool:
    return pd.api.types.is_float_dtype(y)


def compute_entropy(labels: pd.Series) -> float:
    _, class_counts = np.unique(labels, return_counts=True)
    num_samples = len(labels)
    entropy_sum = 0.0
    for count in class_counts:
        p = count / num_samples
        entropy_sum -= p * math.log2(p)
    return entropy_sum


def gini_index(labels: pd.Series) -> float:
    _, counts = np.unique(labels, return_counts=True)
    probabilities = counts / len(labels)
    return 1 - np.sum(probabilities ** 2)


def mse(labels: pd.Series) -> float:
    mean_val = labels.mean()
    return np.mean((labels - mean_val) ** 2)
def information_gain(Y: pd.Series, attr: pd.Series, criterion: str = None):
    if check_ifreal(Y):
        criterion = "mse"
    else:
        if criterion not in ("entropy", "gini"):
            criterion = "entropy"

    if criterion == "entropy":
        parent_impurity = compute_entropy(Y)
    elif criterion == "gini":
        parent_impurity = gini_index(Y)
    else:
        parent_impurity = mse(Y)

    if check_ifreal(attr):
        sorted_vals = np.sort(attr.unique())
        if len(sorted_vals) == 1:
            return 0, None, True

        thresholds = (sorted_vals[:-1] + sorted_vals[1:]) / 2
        best_gain, best_threshold = -np.inf, None

        for t in thresholds:
            left_mask, right_mask = attr <= t, attr > t
            Y_left, Y_right = Y[left_mask], Y[right_mask]
            if len(Y_left) == 0 or len(Y_right) == 0:
                continue
            w_left, w_right = len(Y_left) / len(Y), len(Y_right) / len(Y)
            if criterion == "entropy":
                split_impurity = w_left * compute_entropy(Y_left) + w_right * compute_entropy(Y_right)
            elif criterion == "gini":
                split_impurity = w_left * gini_index(Y_left) + w_right * gini_index(Y_right)
            else:
                split_impurity = w_left * mse(Y_left) + w_right * mse(Y_right)
            gain = parent_impurity - split_impurity
            if gain > best_gain:
                best_gain, best_threshold = gain, t

        return best_gain, best_threshold, True

    else:
        best_gain, best_value = -np.inf, None
        for val in attr.unique():
            left_mask, right_mask = attr == val, attr != val
            Y_left, Y_right = Y[left_mask], Y[right_mask]
            if len(Y_left) == 0 or len(Y_right) == 0:
                continue
            w_left, w_right = len(Y_left) / len(Y), len(Y_right) / len(Y)
            if criterion == "entropy":
                split_impurity = w_left * compute_entropy(Y_left) + w_right * compute_entropy(Y_right)
            elif criterion == "gini":
                split_impurity = w_left * gini_index(Y_left) + w_right * gini_index(Y_right)
            else:
                split_impurity = w_left * mse(Y_left) + w_right * mse(Y_right)
            gain = parent_impurity - split_impurity
            if gain > best_gain:
                best_gain, best_value = gain, val

        return best_gain, best_value, False


def opt_split_attribute(X: pd.DataFrame, y: pd.Series, criterion, features: pd.Series):
    best_attr, best_value, best_gain, best_is_cont = None, None, -np.inf, None
    for attr in features:
        gain, value, is_cont = information_gain(y, X[attr], criterion)
        if gain > best_gain:
            best_gain, best_attr, best_value, best_is_cont = gain, attr, value, is_cont
    return best_attr, best_value, best_is_cont, best_gain


def split_data(X: pd.DataFrame, y: pd.Series, attribute, value, is_continuous: bool):
    if is_continuous:
        left_mask = X[attribute] <= value
    else:
        left_mask = X[attribute] == value
    X_left, y_left = X[left_mask].reset_index(drop=True), y[left_mask].reset_index(drop=True)
    X_right, y_right = X[~left_mask].reset_index(drop=True), y[~left_mask].reset_index(drop=True)
    return X_left, y_left, X_right, y_right
