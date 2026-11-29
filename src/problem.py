"""Định nghĩa bài toán tối ưu: biến quyết định, objective, ràng buộc, bộ đánh giá có log.

Bài toán
--------
    min_x   err_val(x)                    (1 - accuracy trên tập validation)
    s.t.    cost(x) <= C_MAX              (số nút trung bình phải duyệt cho 1 mẫu)
            x in miền hộp (4 biến nguyên/rời rạc, xem BOUNDS)

x = (n_estimators, max_depth, min_samples_leaf, max_features) của RandomForestClassifier.
"""
import time
import numpy as np
from sklearn.datasets import load_digits
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split

DATA_SEED = 0      # seed chia dữ liệu (cố định cho mọi thí nghiệm)
MODEL_SEED = 0     # seed của RandomForest -> err(x) là hàm tất định theo x
C_MAX_DEFAULT = 300.0

# Miền tìm kiếm. Tối ưu hóa trên hộp đơn vị [0,1]^4 rồi giải mã (decode) sang tham số thật.
BOUNDS = {
    "n_estimators":     (5, 150),     # số cây (nguyên)
    "max_depth":        (2, 30),      # độ sâu tối đa (nguyên)
    "min_samples_leaf": (1, 10),      # số mẫu tối thiểu ở lá (nguyên)
    "max_features":     (0.10, 1.00), # tỷ lệ đặc trưng xét mỗi lần tách (bước 0,05)
}
VAR_NAMES = list(BOUNDS)


class BudgetExhausted(Exception):
    """Được ném khi thuật toán đã dùng hết số lần đánh giá cho phép."""


def load_split():
    """Digits (UCI Optical Recognition of Handwritten Digits): 1797 mẫu, 64 đặc trưng, 10 lớp.
    Chia phân tầng 60% train / 20% validation / 20% test. Test chỉ dùng ở bước cuối."""
    X, y = load_digits(return_X_y=True)
    Xtr, Xtmp, ytr, ytmp = train_test_split(X, y, test_size=0.40, stratify=y, random_state=DATA_SEED)
    Xv, Xte, yv, yte = train_test_split(Xtmp, ytmp, test_size=0.50, stratify=ytmp, random_state=DATA_SEED)
    return dict(Xtr=Xtr, ytr=ytr, Xv=Xv, yv=yv, Xte=Xte, yte=yte)


def decode(u):
    """Vector đơn vị u in [0,1]^4 -> cấu hình tham số (làm tròn các biến nguyên)."""
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    lo, hi = BOUNDS["n_estimators"];     n_est = int(round(lo + u[0] * (hi - lo)))
    lo, hi = BOUNDS["max_depth"];        depth = int(round(lo + u[1] * (hi - lo)))
    lo, hi = BOUNDS["min_samples_leaf"]; leaf = int(round(lo + u[2] * (hi - lo)))
    lo, hi = BOUNDS["max_features"];     mf = round(round((lo + u[3] * (hi - lo)) / 0.05) * 0.05, 2)
    return dict(n_estimators=n_est, max_depth=depth, min_samples_leaf=leaf, max_features=float(mf))


def fit_config(cfg, data):
    rf = RandomForestClassifier(random_state=MODEL_SEED, n_jobs=1, **cfg)
    rf.fit(data["Xtr"], data["ytr"])
    return rf


def inference_cost(rf, X):
    """Chi phí suy luận (proxy tất định): số nút trung bình phải duyệt cho 1 mẫu, cộng trên mọi cây."""
    indicator, _ = rf.decision_path(X)
    return float(indicator.sum() / X.shape[0])


def total_nodes(rf):
    return int(sum(e.tree_.node_count for e in rf.estimators_))


def evaluate_config(cfg, data):
    """Huấn luyện trên train, đo trên validation. Không đụng tới test."""
    t0 = time.perf_counter()
    rf = fit_config(cfg, data)
    fit_time = time.perf_counter() - t0
    err = 1.0 - float(rf.score(data["Xv"], data["yv"]))
    return dict(val_err=err, cost=inference_cost(rf, data["Xv"]), nodes=total_nodes(rf), fit_time=fit_time)


def penalized_objective(err, cost, c_max):
    """Quy tắc 'khả thi luôn tốt hơn bất khả thi':
       - khả thi:      obj = err in [0, 1]
       - bất khả thi:  obj = 1 + (cost - c_max)/c_max  > 1  (vi phạm càng lớn càng tệ)"""
    return err if cost <= c_max else 1.0 + (cost - c_max) / c_max


class Evaluator:
    """Bọc objective: đếm số lần đánh giá, kiểm tra ngân sách và ghi log từng lần."""

    def __init__(self, data, method, seed, budget, c_max=C_MAX_DEFAULT, tag="main"):
        self.data, self.method, self.seed = data, method, seed
        self.budget, self.c_max, self.tag = budget, c_max, tag
        self.rows, self.best_obj, self.n = [], np.inf, 0
        self.t0 = time.perf_counter()

    def __call__(self, u):
        if self.n >= self.budget:
            raise BudgetExhausted
        u = np.clip(np.asarray(u, dtype=float), 0, 1)
        cfg = decode(u)
        m = evaluate_config(cfg, self.data)
        obj = penalized_objective(m["val_err"], m["cost"], self.c_max)
        self.n += 1
        self.best_obj = min(self.best_obj, obj)
        self.rows.append(dict(tag=self.tag, method=self.method, seed=self.seed, c_max=self.c_max,
                              eval_idx=self.n, **{f"u{i}": float(u[i]) for i in range(4)}, **cfg, **m,
                              feasible=int(m["cost"] <= self.c_max), obj=obj, best_obj=self.best_obj,
                              elapsed=time.perf_counter() - self.t0))
        return obj
