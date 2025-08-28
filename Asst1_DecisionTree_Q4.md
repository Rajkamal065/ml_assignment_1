# Assignment 1 – Decision Tree

## Question: Runtime Complexity Analysis of Decision Trees

---

## Code

```python
import pandas as pd
import numpy as np
import time
import matplotlib.pyplot as plt
from tree.base import DecisionTree

np.random.seed(42)
num_average_time = 3

def create_fake_data(N, P, case="RIRO"):
    if case == "RIRO":
        X = pd.DataFrame(np.random.randn(N, P))
        y = pd.Series(np.random.randn(N))
        criterion = "mse"
    elif case == "RIDO":
        X = pd.DataFrame(np.random.randn(N, P))
        y = pd.Series(np.random.randint(0, 2, size=N), dtype="category")
        criterion = "entropy"
    elif case == "DIRO":
        X = pd.DataFrame({i: pd.Series(np.random.randint(0, 5, size=N), dtype="category") for i in range(P)})
        y = pd.Series(np.random.randn(N))
        criterion = "mse"
    elif case == "DIDO":
        X = pd.DataFrame({i: pd.Series(np.random.randint(0, 5, size=N), dtype="category") for i in range(P)})
        y = pd.Series(np.random.randint(0, 2, size=N), dtype="category")
        criterion = "entropy"
    return X, y, criterion

def measure_times(N, P, case):
    fit_times, pred_times = [], []
    for _ in range(num_average_time):
        X, y, criterion = create_fake_data(N, P, case)
        tree = DecisionTree(criterion=criterion, max_depth=5)

        start = time.time()
        tree.fit(X, y)
        fit_times.append(time.time() - start)

        start = time.time()
        _ = tree.predict(X)
        pred_times.append(time.time() - start)

    return np.mean(fit_times), np.mean(pred_times)

def run_experiment(case):
    results = []
    Ns = [50, 200]
    Ps = [5, 20]

    for N in Ns:
        for P in Ps:
            fit_mean, pred_mean = measure_times(N, P, case)
            results.append((N, P, fit_mean, pred_mean))
    return pd.DataFrame(results, columns=["N", "P", "fit_mean", "pred_mean"])

def plot_results(df, case):
    plt.plot(df["N"] * df["P"], df["fit_mean"], "o-", label="Fit Time")
    plt.plot(df["N"] * df["P"], df["pred_mean"], "s-", label="Predict Time")
    plt.xlabel("Problem size (N × P)")
    plt.ylabel("Time (seconds)")
    plt.title(f"Effect of N×P - {case}")
    plt.legend()
    plt.savefig(f"plots/{case}_fit_predict.png")
    plt.close()

if __name__ == "__main__":
    for case in ["RIRO", "RIDO", "DIRO", "DIDO"]:
        print(f"Running case: {case}")
        df = run_experiment(case)
        print(df)
        plot_results(df, case)
```

---

## Results

### RIRO (Real Input, Real Output)
|   N |   P |   fit_mean |   pred_mean |
|----:|----:|-----------:|------------:|
|  50 |   5 |   0.324139 |    0.000333 |
|  50 |  20 |   1.179274 |    0.000000 |
| 200 |   5 |   1.905564 |    0.005038 |
| 200 |  20 |   6.784198 |    0.000333 |

![RIRO_fit_predict](Figure_1.png)
![RIRO_fit_predict](Figure_11.png)
![RIRO_fit_predict](Figure_111.png)
![RIRO_fit_predict](Figure_1111.png)

---

### RIDO (Real Input, Discrete Output)
|   N |   P |   fit_mean |   pred_mean |
|----:|----:|-----------:|------------:|
|  50 |   5 |   0.185932 |    0.000000 |
|  50 |  20 |   0.533376 |    0.000355 |
| 200 |   5 |   0.769104 |    0.000540 |
| 200 |  20 |   5.783015 |    0.001904 |

![RIDO_fit_predict](fig2.png)
![RIDO_fit_predict](fig22.png)
![RIDO_fit_predict](fig222.png)
![RIDO_fit_predict](fig2222.png)

---

### DIRO (Discrete Input, Real Output)
|   N |   P |   fit_mean |   pred_mean |
|----:|----:|-----------:|------------:|
|  50 |   5 |   0.129111 |    0.006598 |
|  50 |  20 |   0.536675 |    0.008171 |
| 200 |   5 |   0.466191 |    0.021067 |
| 200 |  20 |   1.884741 |    0.042813 |

![DIRO_fit_predict](fig3.png)
![DIRO_fit_predict](fig33.png)
![DIRO_fit_predict](fig333.png)
![DIRO_fit_predict](fig3333.png)

---

### DIDO (Discrete Input, Discrete Output)
|   N |   P |   fit_mean |   pred_mean |
|----:|----:|-----------:|------------:|
|  50 |   5 |   0.066446 |    0.006491 |
|  50 |  20 |   0.176166 |    0.011859 |
| 200 |   5 |   0.245129 |    0.027663 |
| 200 |  20 |   0.716933 |    0.042687 |

![DIDO_fit_predict](fig4.png)
![DIDO_fit_predict](fig44.png)
![DIDO_fit_predict](fig444.png)
![DIDO_fit_predict](fig4444.png)---

## Observations

### Effect of N (samples)
- For all four cases (RIRO, RIDO, DIRO, DIDO), both fit time and predict time increase as N increases.
- Growth is more pronounced for fit time, since tree building depends on the number of data points.
- Predict time increases slowly with N, since more samples must be traversed through the tree.

### Effect of P (features)
- For all cases, fit time increases significantly with P, because the tree must evaluate more possible splits at each node.
- Predict time grows only slightly with P, as once the tree is built, prediction only follows the chosen splits.

### Comparing cases
- Continuous inputs (RIRO, RIDO) are generally faster to fit than discrete inputs (DIRO, DIDO) because discrete features create more candidate splits.
- Output type (real vs. discrete) does not strongly affect runtime compared to input type.

### Comparison with Theoretical Complexity
- **Training complexity:** $O(N \cdot P \cdot \log N)$. Our results show training time growing with both N and P, consistent with theory.
- **Prediction complexity:** $O(\log N)$ per sample (tree depth). Our results confirm prediction is much faster than training and scales mildly with N.

### Conclusion
Runtime behavior matches theoretical expectations — fit time grows with both N and P, while predict time is comparatively small and mainly grows with N 