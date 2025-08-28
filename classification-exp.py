import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from tree.base import DecisionTree
from metrics import accuracy, precision, recall
from sklearn.datasets import make_classification
from sklearn.model_selection import KFold

np.random.seed(42)

X, y = make_classification(
    n_features=2, n_redundant=0, n_informative=2,
    random_state=1, n_clusters_per_class=2, class_sep=0.5
)

X = pd.DataFrame(X)
y = pd.Series(y, dtype="category")

plt.scatter(X.iloc[:, 0], X.iloc[:, 1], c=y)
plt.show()

split = int(0.7 * len(X))
X_train, X_test = X.iloc[:split], X.iloc[split:]
y_train, y_test = y.iloc[:split], y.iloc[split:]

tree = DecisionTree(criterion="entropy", max_depth=5)
tree.fit(X_train, y_train)
y_hat = tree.predict(X_test)

print("Accuracy:", accuracy(y_hat, y_test))
for cls in y.unique():
    print(f"Precision (class {cls}):", precision(y_hat, y_test, cls))
    print(f"Recall (class {cls}):", recall(y_hat, y_test, cls))

outer_kf = KFold(n_splits=5, shuffle=True, random_state=42)
depth_candidates = [2, 3, 4, 5, 6, 7]
outer_results = []

for outer_train_idx, outer_test_idx in outer_kf.split(X):
    X_train_outer, X_test_outer = X.iloc[outer_train_idx], X.iloc[outer_test_idx]
    y_train_outer, y_test_outer = y.iloc[outer_train_idx], y.iloc[outer_test_idx]

    inner_kf = KFold(n_splits=3, shuffle=True, random_state=42)
    depth_scores = {}

    for d in depth_candidates:
        scores = []
        for inner_train_idx, inner_val_idx in inner_kf.split(X_train_outer):
            X_train_inner, X_val = X_train_outer.iloc[inner_train_idx], X_train_outer.iloc[inner_val_idx]
            y_train_inner, y_val = y_train_outer.iloc[inner_train_idx], y_train_outer.iloc[inner_val_idx]

            tree = DecisionTree(criterion="entropy", max_depth=d)
            tree.fit(X_train_inner, y_train_inner)
            y_hat_val = tree.predict(X_val)
            scores.append(accuracy(y_hat_val, y_val))

        depth_scores[d] = np.mean(scores)

    if depth_scores:  
        best_d = max(depth_scores, key=depth_scores.get)
    else:
        best_d = 3  # fallback default

    tree = DecisionTree(criterion="entropy", max_depth=best_d)
    tree.fit(X_train_outer, y_train_outer)
    y_hat_outer = tree.predict(X_test_outer)
    outer_acc = accuracy(y_hat_outer, y_test_outer)

    outer_results.append((best_d, outer_acc))
    print(f"Outer fold best depth={best_d}, test accuracy={outer_acc:.3f}")

best_depths = [d for d, _ in outer_results]
print("Best depths across outer folds:", best_depths)
print("Optimum depth (mode):", max(set(best_depths), key=best_depths.count))
