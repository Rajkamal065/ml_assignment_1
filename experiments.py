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

def plot_by_N(df, case, fixed_P):
    df_fixedP = df[df["P"] == fixed_P]
    plt.plot(df_fixedP["N"], df_fixedP["fit_mean"], "o-", label="Fit Time")
    plt.plot(df_fixedP["N"], df_fixedP["pred_mean"], "s-", label="Predict Time")
    plt.xlabel("N (samples)")
    plt.ylabel("Time (seconds)")
    plt.title(f"{case}: Time vs N (P={fixed_P})")
    plt.legend()
    plt.show()

def plot_by_P(df, case, fixed_N):
    df_fixedN = df[df["N"] == fixed_N]
    plt.plot(df_fixedN["P"], df_fixedN["fit_mean"], "o-", label="Fit Time")
    plt.plot(df_fixedN["P"], df_fixedN["pred_mean"], "s-", label="Predict Time")
    plt.xlabel("P (features)")
    plt.ylabel("Time (seconds)")
    plt.title(f"{case}: Time vs P (N={fixed_N})")
    plt.legend()
    plt.show()

if __name__ == "__main__":
    for case in ["RIRO", "RIDO", "DIRO", "DIDO"]:
        print(f"Running case: {case}")
        df = run_experiment(case)
        print(df)

        plot_by_N(df, case, fixed_P=5)
        plot_by_N(df, case, fixed_P=20)
        plot_by_P(df, case, fixed_N=50)
        plot_by_P(df, case, fixed_N=200)
