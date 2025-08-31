"""
Decision Tree implementation that handles all 4 cases with example usage:
> Discrete input, discrete output
> Discrete input, real output
> Real input, discrete output
> Real input, real output
"""
from dataclasses import dataclass
from typing import Literal

import numpy as np
import pandas as pd
from .utils import *


np.random.seed(42)

class TreeNode:
    def __init__(self, is_leaf=False, prediction=None, feature=None, threshold=None, is_continuous=False):
        self.is_leaf = is_leaf
        self.prediction = prediction
        self.feature = feature
        self.threshold = threshold
        self.is_continuous = is_continuous
        self.children = {}  # for discrete splits
        self.left = None    # for continuous splits
        self.right = None


def build_tree(X, y, depth, max_depth, criterion, opt_split_attribute):
    # --- stopping conditions ---
    if len(y.unique()) == 1:  # pure node
        return TreeNode(is_leaf=True, prediction=y.iloc[0])
    if depth >= max_depth or X.empty:
        if check_ifreal(y):
            return TreeNode(is_leaf=True, prediction=y.mean())  # regression leaf
        else:
            return TreeNode(is_leaf=True, prediction=y.mode()[0])  # classification leaf

    # --- find best split ---
    features = X.columns
    best_attr, best_value, is_continuous, best_gain = opt_split_attribute(X, y, criterion, features)

    if best_attr is None or best_gain <= 0:
        if check_ifreal(y):
            return TreeNode(is_leaf=True, prediction=y.mean())
        else:
            return TreeNode(is_leaf=True, prediction=y.mode()[0])

    node = TreeNode(feature=best_attr, threshold=best_value, is_continuous=is_continuous)

    # --- continuous split ---
    if is_continuous:
        X_left, y_left, X_right, y_right = split_data(X, y, best_attr, best_value, True)
        node.left = build_tree(X_left, y_left, depth + 1, max_depth, criterion, opt_split_attribute)
        node.right = build_tree(X_right, y_right, depth + 1, max_depth, criterion, opt_split_attribute)
    
    # --- discrete split ---
    else:
        for val in X[best_attr].unique():
            X_left, y_left, X_right, y_right = split_data(X, y, best_attr, val, False)
            if len(y_left) == 0:
                if check_ifreal(y):
                    child = TreeNode(is_leaf=True, prediction=y.mean())
                else:
                    child = TreeNode(is_leaf=True, prediction=y.mode()[0])
            else:
                child = build_tree(X_left, y_left, depth + 1, max_depth, criterion, opt_split_attribute)
            node.children[val] = child

    return node


@dataclass
class DecisionTree:
    criterion: Literal["entropy", "gini", "mse"]
    max_depth: int

    def __init__(self, criterion, max_depth=5):
        self.criterion = criterion
        self.max_depth = max_depth
        self.root = None

    def fit(self, X: pd.DataFrame, y: pd.Series) -> None:
        """ Train and construct the decision tree. """
        self.root = build_tree(X, y, depth=0, max_depth=self.max_depth,
                               criterion=self.criterion, opt_split_attribute=opt_split_attribute)

    def predict(self, X: pd.DataFrame) -> pd.Series:
        """ Predict values for test inputs. """
        def _predict_one(x, node: TreeNode):
            if node.is_leaf:
                return node.prediction

            if node.is_continuous:
                if x[node.feature] <= node.threshold:
                    return _predict_one(x, node.left)
                else:
                    return _predict_one(x, node.right)
            else:
                val = x[node.feature]
                if val in node.children:
                    return _predict_one(x, node.children[val])
                else:
                    # unseen category → fallback
                    return node.prediction

        return X.apply(lambda row: _predict_one(row, self.root), axis=1)

    def _print_tree(self, node: TreeNode, indent=""):
        if node.is_leaf:
            print(indent + f"Prediction: {node.prediction}")
            return

        if node.is_continuous:
            print(indent + f"?( {node.feature} <= {node.threshold:.3f} )")
            print(indent + "-> True:")
            self._print_tree(node.left, indent + "   ")
            print(indent + "-> False:")
            self._print_tree(node.right, indent + "   ")
        else:
            print(indent + f"Split on {node.feature}")
            for val, child in node.children.items():
                print(indent + f"-> {val}:")
                self._print_tree(child, indent + "   ")

    def plot(self) -> None:
        """ Pretty-print the tree structure. """
        self._print_tree(self.root)


