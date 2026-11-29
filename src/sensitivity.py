"""Sensitivity: thay đổi mức ràng buộc C_MAX và chạy lại phương pháp tốt nhất ở thí nghiệm chính.
    python -m src.sensitivity"""
import json
import numpy as np, pandas as pd
from .problem import load_split
from .run_experiments import run_one

C_LEVELS = [100.0, 200.0, 500.0, 1000.0]      # 300 lấy từ thí nghiệm chính (seed 0-4)
SEEDS = range(5)


def pick_main_method(runs):
    """Phương pháp ngẫu nhiên có median best_val_err thấp nhất (run không khả thi tính là 1.0).
    Hòa median -> chọn mean thấp hơn (quy tắc phá hòa; ở kết quả thực tế median của DE/GA/PSO bằng nhau)."""
    r = runs[runs.method != "Grid"].copy()
    r["e"] = r.best_val_err.fillna(1.0)
    g = r.groupby("method").e.agg(["median", "mean"]).sort_values(["median", "mean"])
    return g.index[0]


def main(budget=80):
    runs = pd.read_csv("results/runs.csv")
    method = pick_main_method(runs)
    data = load_split()
    rows = []
    for c in C_LEVELS:
        for s in SEEDS:
            r, _ = run_one(data, method, s, budget, c, tag="sens")
            rows += r
            print(method, "C_MAX", c, "seed", s, flush=True)
    pd.DataFrame(rows).to_csv("results/sensitivity.csv", index=False)
    json.dump(dict(method=method, c_levels=C_LEVELS + [300.0], seeds=list(SEEDS)), open("results/sensitivity_meta.json", "w"))


if __name__ == "__main__":
    main()
