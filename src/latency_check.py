"""Kiểm chứng proxy chi phí: so sánh 'số nút duyệt/mẫu' với latency đo thực tế (µs/mẫu).
    python -m src.latency_check"""
import time
import numpy as np, pandas as pd
from scipy.stats import spearmanr
from .problem import load_split, decode, fit_config, inference_cost


def measure_latency_us(rf, X, repeats=7):
    """Latency trung vị (µs/mẫu) của predict theo batch trên X, 1 luồng."""
    ts = []
    for _ in range(repeats):
        t0 = time.perf_counter(); rf.predict(X); ts.append(time.perf_counter() - t0)
    return float(np.median(ts) / len(X) * 1e6)


def main(n=60):
    data = load_split(); rng = np.random.default_rng(123); rows = []
    for _ in range(n):
        cfg = decode(rng.uniform(0, 1, 4)); rf = fit_config(cfg, data)
        rows.append(dict(**cfg, cost=inference_cost(rf, data["Xv"]),
                         latency_us=measure_latency_us(rf, data["Xv"])))
    df = pd.DataFrame(rows); df.to_csv("results/latency_check.csv", index=False)
    rho, p = spearmanr(df.cost, df.latency_us)
    print(f"Spearman(cost, latency) = {rho:.3f} (p={p:.2e}, n={n})")


if __name__ == "__main__":
    main()
