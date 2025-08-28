from typing import Union
import pandas as pd
import numpy as np


def accuracy(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Calculate accuracy: (correct predictions / total samples).
    Works for classification tasks.
    """
    assert isinstance(y_hat, pd.Series), "y_hat must be a pandas Series"
    assert isinstance(y, pd.Series), "y must be a pandas Series"
    assert y_hat.size == y.size, "y_hat and y must have the same length"
    assert y.size > 0, "y cannot be empty"

    correct = (y_hat == y).sum()
    return correct / y.size


def precision(y_hat: pd.Series, y: pd.Series, cls: Union[int, str]) -> float:
    """
    Precision = TP / (TP + FP)
    """
    assert y_hat.size == y.size, "y_hat and y must have the same length"
    assert y.size > 0, "y cannot be empty"

    tp = ((y_hat == cls) & (y == cls)).sum()
    fp = ((y_hat == cls) & (y != cls)).sum()

    if tp + fp == 0:
        return 0.0  # undefined → return 0 to avoid ZeroDivisionError

    return tp / (tp + fp)


def recall(y_hat: pd.Series, y: pd.Series, cls: Union[int, str]) -> float:
    """
    Recall = TP / (TP + FN)
    """
    assert y_hat.size == y.size, "y_hat and y must have the same length"
    assert y.size > 0, "y cannot be empty"

    tp = ((y_hat == cls) & (y == cls)).sum()
    fn = ((y_hat != cls) & (y == cls)).sum()

    if tp + fn == 0:
        return 0.0  # undefined → return 0

    return tp / (tp + fn)


def rmse(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Root Mean Squared Error (for regression tasks).
    """
    assert y_hat.size == y.size, "y_hat and y must have the same length"
    assert y.size > 0, "y cannot be empty"

    return np.sqrt(np.mean((y_hat - y) ** 2))


def mae(y_hat: pd.Series, y: pd.Series) -> float:
    """
    Mean Absolute Error (for regression tasks).
    """
    assert y_hat.size == y.size, "y_hat and y must have the same length"
    assert y.size > 0, "y cannot be empty"

    return np.mean(np.abs(y_hat - y))
