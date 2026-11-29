"""Sinh bảng tổng hợp và hình từ log trong results/.   python -m src.analyze"""
import json, os
import numpy as np, pandas as pd
import matplotlib; matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, spearmanr

TARGET_ERR = 0.05            # mục tiêu mô tả: accuracy validation >= 95% (đặt trước khi xem kết quả)
COL = {"Random": "#7f7f7f", "Grid": "#8c564b", "GA": "#1f77b4", "PSO": "#ff7f0e", "DE": "#2ca02c"}
os.makedirs("figures", exist_ok=True)


def first_idx(df, cond):
    d = df[cond]
    return int(d.eval_idx.min()) if len(d) else np.nan


def per_run_table(ev):
    rows = []
    for (m, s), d in ev.groupby(["method", "seed"]):
        f = d[d.feasible == 1]
        best = f.sort_values(["val_err", "cost"]).iloc[0] if len(f) else None
        rows.append(dict(method=m, seed=s, runtime_s=d.elapsed.max(), n_feasible=len(f),
                         best_val_err=best.val_err if best is not None else np.nan,
                         best_cost=best.cost if best is not None else np.nan,
                         evals_first_feasible=first_idx(d, d.feasible == 1),
                         evals_to_target=first_idx(d, (d.feasible == 1) & (d.val_err <= TARGET_ERR))))
    return pd.DataFrame(rows)


def summary(pr):
    rows = []
    for m in ["Random", "Grid", "GA", "PSO", "DE"]:
        d = pr[pr.method == m]; e = d.best_val_err
        rows.append(dict(method=m, runs=len(d), feasible_rate=e.notna().mean(),
                         mean_err=e.mean(), std_err=e.std(ddof=1) if len(d) > 1 else 0.0,
                         median_err=e.median(), worst_err=e.max(),
                         median_evals_first_feasible=d.evals_first_feasible.median(),
                         target_success=d.evals_to_target.notna().mean(),
                         median_evals_to_target=d.evals_to_target.median(),
                         mean_best_cost=d.best_cost.mean(), mean_runtime_s=d.runtime_s.mean()))
    s = pd.DataFrame(rows)
    rnd = pr[pr.method == "Random"].best_val_err.fillna(1.0)
    pv = {}
    for m in ["GA", "PSO", "DE"]:
        x = pr[pr.method == m].best_val_err.fillna(1.0)
        pv[m] = mannwhitneyu(x, rnd, alternative="less").pvalue
    s["p_vs_random(one-sided)"] = s.method.map(pv)
    return s


def best_so_far_matrix(ev, m, budget):
    mats = []
    for s, d in ev[ev.method == m].groupby("seed"):
        d = d.sort_values("eval_idx")
        v = np.where(d.feasible == 1, d.val_err, np.inf)
        b = np.minimum.accumulate(v)
        b = np.concatenate([b, np.full(budget - len(b), b[-1])]) if len(b) < budget else b
        mats.append(b)
    return np.array(mats)


def pareto(df):
    d = df.sort_values(["cost", "val_err"]); best, keep = np.inf, []
    for i, r in d.iterrows():
        if r.val_err < best - 1e-12:
            best = r.val_err; keep.append(i)
    return d.loc[keep]


def main():
    ev = pd.read_csv("results/evaluations.csv"); cfg = json.load(open("results/config.json"))
    final = json.load(open("results/final_config.json")); fc = pd.read_csv("results/final_comparison.csv")
    budget, c_max = cfg["budget"], cfg["c_max"]
    pr = per_run_table(ev); pr.to_csv("results/per_run_summary.csv", index=False)
    sm = summary(pr); sm.to_csv("results/summary_methods.csv", index=False)
    print(sm.round(4).to_string(index=False))

    # Fig 2: hội tụ
    fig, ax = plt.subplots(figsize=(7.5, 4.5))
    for m in ["Random", "GA", "PSO", "DE"]:
        M = best_so_far_matrix(ev, m, budget); x = np.arange(1, budget + 1)
        med = np.median(M, axis=0); q1, q3 = np.percentile(M, 25, axis=0), np.percentile(M, 75, axis=0)
        ok = np.isfinite(med)
        ax.plot(x[ok], med[ok], color=COL[m], label=f"{m} (median, 10 seed)")
        ax.fill_between(x[ok], np.where(np.isfinite(q1), q1, np.nan)[ok], np.where(np.isfinite(q3), q3, np.nan)[ok], color=COL[m], alpha=.15)
    g = ev[ev.method == "Grid"].sort_values("eval_idx")
    gb = np.minimum.accumulate(np.where(g.feasible == 1, g.val_err, np.inf)); okg = np.isfinite(gb)
    ax.plot(g.eval_idx[okg], gb[okg], color=COL["Grid"], ls="--", label="Grid (64 điểm)")
    b1 = fc[fc.name.str.startswith("B1")].val_err.iloc[0]
    ax.axhline(b1, color="k", ls=":", lw=1, label="B1: RF nhỏ theo kinh nghiệm")
    ax.set_xlabel("Số lần đánh giá hàm"); ax.set_ylabel("Best-so-far validation error (khả thi)")
    ax.set_title(f"Hội tụ dưới ràng buộc cost ≤ {c_max:g}"); ax.grid(alpha=.3); ax.legend(fontsize=8)
    ax.set_ylim(0.02, 0.12); fig.tight_layout(); fig.savefig("figures/fig_convergence.png", dpi=160); plt.close(fig)

    # Fig 3: Pareto / trade-off
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for m in ["Random", "Grid", "GA", "PSO", "DE"]:
        d = ev[ev.method == m]; ax.scatter(d.cost, d.val_err, s=7, alpha=.35, color=COL[m], label=m)
    P = pareto(ev); ax.step(P.cost, P.val_err, where="post", color="k", lw=1.5, label="Pareto front (mọi lần chạy)")
    ax.axvline(c_max, color="red", ls="--", lw=1.2, label=f"C_MAX = {c_max:g}")
    for _, r in fc.iterrows():
        mk = "*" if r["name"].startswith("FINAL") else "D"
        ax.scatter(r.cost_val, r.val_err, marker=mk, s=140 if mk == "*" else 60, edgecolor="k", color="gold" if mk == "*" else "white", zorder=5)
        ax.annotate(r["name"].split(":")[0], (r.cost_val, r.val_err), textcoords="offset points", xytext=(6, 6), fontsize=8)
    ax.set_xscale("log"); ax.set_ylim(0.0, 0.25)
    ax.set_xlabel("Chi phí suy luận: số nút duyệt / mẫu (log)"); ax.set_ylabel("Validation error")
    ax.set_title("Trade-off độ chính xác – chi phí (mọi cấu hình đã đánh giá)"); ax.grid(alpha=.3, which="both"); ax.legend(fontsize=7)
    fig.tight_layout(); fig.savefig("figures/fig_pareto.png", dpi=160); plt.close(fig)

    # Fig 4: ổn định (boxplot)
    fig, ax = plt.subplots(figsize=(6.5, 4.2)); order = ["Random", "GA", "PSO", "DE"]
    data = [pr[pr.method == m].best_val_err.fillna(1.0).values for m in order]
    ax.boxplot(data); ax.set_xticks(range(1, 5)); ax.set_xticklabels(order)
    for k, d in enumerate(data):
        ax.scatter(np.random.default_rng(0).normal(k + 1, 0.04, len(d)), d, s=14, color="k", alpha=.5, zorder=3)
    gv = pr[pr.method == "Grid"].best_val_err.iloc[0]; ax.axhline(gv, color=COL["Grid"], ls="--", label="Grid")
    ax.axhline(b1, color="k", ls=":", label="B1"); ax.legend(fontsize=8)
    ax.set_ylabel("Best feasible validation error"); ax.set_title("Độ ổn định qua 10 seed (ngân sách 80 evals)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("figures/fig_stability.png", dpi=160); plt.close(fig)

    # Fig 5: sensitivity theo C_MAX
    if os.path.exists("results/sensitivity.csv"):
        meta = json.load(open("results/sensitivity_meta.json")); se = pd.read_csv("results/sensitivity.csv")
        base = ev[(ev.method == meta["method"]) & (ev.seed < 5)]
        allv = pd.concat([se, base.assign(c_max=300.0)]); rows = []
        for c, d in allv.groupby("c_max"):
            vals = []
            for s, dd in d.groupby("seed"):
                f = dd[dd.c_max == c]; f = f[f.cost <= c]
                vals.append(f.val_err.min() if len(f) else np.nan)
            vals = np.array(vals); rows.append(dict(c_max=c, mean_err=np.nanmean(vals), std_err=np.nanstd(vals, ddof=1),
                                                  feasible_rate=np.mean(~np.isnan(vals))))
        sens = pd.DataFrame(rows).sort_values("c_max"); sens.to_csv("results/sensitivity_summary.csv", index=False)
        print(sens.round(4).to_string(index=False))
        fig, ax = plt.subplots(figsize=(6, 4))
        ax.errorbar(sens.c_max, sens.mean_err, yerr=sens.std_err, marker="o", capsize=3)
        ax.set_xscale("log"); ax.set_xlabel("C_MAX (số nút duyệt / mẫu)"); ax.set_ylabel("Best feasible validation error (mean ± std, 5 seed)")
        ax.set_title(f"Sensitivity theo mức ràng buộc ({meta['method']})"); ax.grid(alpha=.3, which="both")
        fig.tight_layout(); fig.savefig("figures/fig_sensitivity.png", dpi=160); plt.close(fig)

    # Fig 6: proxy vs latency
    if os.path.exists("results/latency_check.csv"):
        lc = pd.read_csv("results/latency_check.csv"); rho, p = spearmanr(lc.cost, lc.latency_us)
        fig, ax = plt.subplots(figsize=(5.5, 4))
        ax.scatter(lc.cost, lc.latency_us, s=16); ax.set_xlabel("Proxy: số nút duyệt / mẫu"); ax.set_ylabel("Latency đo thực (µs / mẫu)")
        ax.set_title(f"Proxy vs latency thật (Spearman ρ = {rho:.2f}, n = {len(lc)})"); ax.grid(alpha=.3)
        fig.tight_layout(); fig.savefig("figures/fig_proxy_latency.png", dpi=160); plt.close(fig)

    # Fig 7: lịch sử tìm kiếm của phương pháp được chọn (seed 0)
    d = ev[(ev.method == final["method"]) & (ev.seed == 0)]
    fig, ax = plt.subplots(figsize=(6.5, 4.4))
    sc = ax.scatter(d.n_estimators, d.max_depth, c=np.where(d.feasible == 1, d.val_err, np.nan), cmap="viridis_r", s=40, edgecolor="k", lw=.3)
    ax.scatter(d.n_estimators[d.feasible == 0], d.max_depth[d.feasible == 0], marker="x", color="red", s=25, label="bất khả thi")
    plt.colorbar(sc, label="validation error (điểm khả thi)")
    ax.set_xlabel("n_estimators"); ax.set_ylabel("max_depth"); ax.legend(fontsize=8)
    ax.set_title(f"Lịch sử tìm kiếm {final['method']} (seed 0, 80 evals)"); ax.grid(alpha=.3)
    fig.tight_layout(); fig.savefig("figures/fig_search_history.png", dpi=160); plt.close(fig)

    P[["method", "seed", "n_estimators", "max_depth", "min_samples_leaf", "max_features", "val_err", "cost"]].to_csv("results/pareto_front.csv", index=False)
    print("Pareto points:", len(P))


if __name__ == "__main__":
    main()
