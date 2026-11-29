"""Chạy thí nghiệm chính: mọi phương pháp, nhiều seed, cùng ngân sách; ghi log CSV/JSON.
    python -m src.run_experiments [--budget 80] [--seeds 10] [--c-max 300]"""
import argparse, json, os, platform, sys, time
import numpy as np, pandas as pd
import sklearn, scipy
from .problem import load_split, Evaluator, C_MAX_DEFAULT, DATA_SEED, MODEL_SEED
from .optimizers import METHODS, STOCHASTIC


def run_one(data, method, seed, budget, c_max, tag="main"):
    ev = Evaluator(data, method, seed, budget, c_max, tag)
    t0 = time.perf_counter()
    METHODS[method](ev, seed)
    return ev.rows, time.perf_counter() - t0


def cpu_name():
    try:
        for line in open("/proc/cpuinfo"):
            if "model name" in line:
                return line.split(":")[1].strip()
    except OSError:
        pass
    return platform.processor() or "unknown"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--budget", type=int, default=80)
    ap.add_argument("--seeds", type=int, default=10)
    ap.add_argument("--c-max", type=float, default=C_MAX_DEFAULT)
    ap.add_argument("--out", default="results")
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    data = load_split()
    all_rows, runs = [], []
    for m in METHODS:
        seeds = range(a.seeds) if m in STOCHASTIC else [0]
        for s in seeds:
            rows, rt = run_one(data, m, s, a.budget, a.c_max)
            all_rows += rows
            df = pd.DataFrame(rows); feas = df[df.feasible == 1]
            runs.append(dict(method=m, seed=s, n_evals=len(df), runtime_s=rt,
                             best_val_err=feas.val_err.min() if len(feas) else np.nan,
                             n_feasible=len(feas)))
            print(f"{m:7s} seed={s} evals={len(df)} best_feasible_err={runs[-1]['best_val_err']:.4f} "
                  f"time={rt:.1f}s", flush=True)
    pd.DataFrame(all_rows).to_csv(f"{a.out}/evaluations.csv", index=False)
    pd.DataFrame(runs).to_csv(f"{a.out}/runs.csv", index=False)
    json.dump(dict(budget=a.budget, seeds=a.seeds, c_max=a.c_max, data_seed=DATA_SEED, model_seed=MODEL_SEED,
                   python=sys.version.split()[0], sklearn=sklearn.__version__, scipy=scipy.__version__,
                   numpy=np.__version__, cpu=cpu_name(), cores_used=1),
              open(f"{a.out}/config.json", "w"), indent=2)


if __name__ == "__main__":
    main()
