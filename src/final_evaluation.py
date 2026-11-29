"""Chốt nghiệm cuối và đánh giá trên TEST đúng một lần.
Quy tắc chọn (đặt trước khi xem test): phương pháp có median best_val_err thấp nhất; trong mọi lần
đánh giá khả thi của phương pháp đó, chọn val_err nhỏ nhất, hòa thì chi phí thấp hơn, rồi ít nút hơn.
    python -m src.final_evaluation"""
import json
import numpy as np, pandas as pd
from scipy.stats import binomtest
from sklearn.ensemble import RandomForestClassifier
from .problem import load_split, fit_config, inference_cost, total_nodes, MODEL_SEED, C_MAX_DEFAULT
from .latency_check import measure_latency_us
from .sensitivity import pick_main_method

BASELINES = {
    "B0: sklearn default RF (100 cây)": dict(),                                    # mặc định của thư viện
    "B1: RF nhỏ theo kinh nghiệm (30 cây, depth 8)": dict(n_estimators=30, max_depth=8),  # chọn trước, không tune
}


def evaluate(name, cfg, data, c_max):
    rf = RandomForestClassifier(random_state=MODEL_SEED, n_jobs=1, **cfg).fit(data["Xtr"], data["ytr"])
    k = int((rf.predict(data["Xte"]) == data["yte"]).sum()); n = len(data["yte"])
    ci = binomtest(k, n).proportion_ci(method="wilson")
    cost_v = inference_cost(rf, data["Xv"])
    return dict(name=name, config=json.dumps({**cfg}), val_err=1 - rf.score(data["Xv"], data["yv"]),
                cost_val=cost_v, feasible=int(cost_v <= c_max), nodes=total_nodes(rf),
                test_acc=k / n, test_ci_low=ci.low, test_ci_high=ci.high,
                latency_us=measure_latency_us(rf, data["Xte"]))


def main():
    data = load_split()
    ev = pd.read_csv("results/evaluations.csv"); runs = pd.read_csv("results/runs.csv")
    c_max = json.load(open("results/config.json"))["c_max"]
    method = pick_main_method(runs)
    cand = ev[(ev.method == method) & (ev.feasible == 1)].sort_values(["val_err", "cost", "nodes"])
    best = cand.iloc[0]
    final_cfg = dict(n_estimators=int(best.n_estimators), max_depth=int(best.max_depth),
                     min_samples_leaf=int(best.min_samples_leaf), max_features=float(best.max_features))
    rows = [evaluate(n, c, data, c_max) for n, c in BASELINES.items()]
    # baseline phương pháp tìm kiếm: Random Search (lần chạy tốt nhất theo validation)
    rs = ev[(ev.method == "Random") & (ev.feasible == 1)].sort_values(["val_err", "cost", "nodes"]).iloc[0]
    rs_cfg = dict(n_estimators=int(rs.n_estimators), max_depth=int(rs.max_depth),
                  min_samples_leaf=int(rs.min_samples_leaf), max_features=float(rs.max_features))
    rows.append(evaluate("B2: Random Search (best of 10 seeds)", rs_cfg, data, c_max))
    rows.append(evaluate(f"FINAL h*: {method} (best of 10 seeds)", final_cfg, data, c_max))
    out = pd.DataFrame(rows); out.to_csv("results/final_comparison.csv", index=False)
    json.dump(dict(method=method, config=final_cfg, c_max=c_max, found_in_seed=int(best.seed),
                   eval_idx=int(best.eval_idx)), open("results/final_config.json", "w"), indent=2)
    pd.set_option("display.width", 200)
    print(out.drop(columns=["config"]).round(4).to_string(index=False))
    print("h* =", final_cfg, "| selected method:", method)


if __name__ == "__main__":
    main()
