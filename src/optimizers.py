"""Các phương pháp tối ưu (black-box, không dùng gradient). Mọi thuật toán làm việc trên hộp đơn vị
[0,1]^4 và dừng khi Evaluator ném BudgetExhausted (cùng ngân sách số lần đánh giá)."""
import itertools
import numpy as np
from scipy.optimize import differential_evolution
from .problem import BudgetExhausted, BOUNDS


def random_search(ev, seed, dim=4):
    rng = np.random.default_rng(seed)
    try:
        while True:
            ev(rng.uniform(0, 1, dim))
    except BudgetExhausted:
        pass


def grid_search(ev, seed=0):
    """Lưới 4x4x4 trên (n_estimators, max_depth, max_features), min_samples_leaf = 1. Tất định (64 điểm)."""
    def to_u(v, key):
        lo, hi = BOUNDS[key]; return (v - lo) / (hi - lo)
    n_levels, d_levels, f_levels = [20, 60, 100, 150], [4, 8, 14, 24], [0.2, 0.4, 0.7, 1.0]
    try:
        for n, d, f in itertools.product(n_levels, d_levels, f_levels):
            ev(np.array([to_u(n, "n_estimators"), to_u(d, "max_depth"), 0.0, to_u(f, "max_features")]))
    except BudgetExhausted:
        pass


def genetic_algorithm(ev, seed, dim=4, pop_size=16, n_elite=2, p_mut=0.25, sigma=0.10, tour_k=3):
    """GA số thực: tournament selection + arithmetic crossover + Gaussian mutation + elitism.
    Elite giữ nguyên fitness (không đánh giá lại) để không lãng phí ngân sách."""
    rng = np.random.default_rng(seed)
    pop = rng.uniform(0, 1, (pop_size, dim)); fit = np.full(pop_size, np.inf)
    try:
        for i in range(pop_size):
            fit[i] = ev(pop[i])
        while True:
            order = np.argsort(fit); pop, fit = pop[order], fit[order]
            elite, elite_fit = pop[:n_elite].copy(), fit[:n_elite].copy()
            n_child = pop_size - n_elite
            parents = []
            for _ in range(n_child):
                ids = rng.integers(0, pop_size, tour_k)
                parents.append(pop[ids[np.argmin(fit[ids])]])
            parents = np.array(parents)
            children = []
            for i in range(0, n_child, 2):
                p1, p2 = parents[i], parents[(i + 1) % n_child]
                a = rng.random(dim)
                children += [a * p1 + (1 - a) * p2, a * p2 + (1 - a) * p1]
            children = np.array(children[:n_child])
            children += (rng.random(children.shape) < p_mut) * rng.normal(0, sigma, children.shape)
            children = np.clip(children, 0, 1)
            pop = np.vstack([elite, children])
            fit = np.concatenate([elite_fit, np.full(n_child, np.inf)])
            for j in range(n_child):
                fit[n_elite + j] = ev(children[j])
    except BudgetExhausted:
        pass


def pso(ev, seed, dim=4, swarm=16, w=0.72, c1=1.5, c2=1.5):
    """PSO gbest cơ bản (như Lab 8), vị trí được cắt trong [0,1]^4."""
    rng = np.random.default_rng(seed)
    x = rng.uniform(0, 1, (swarm, dim)); v = rng.uniform(-0.25, 0.25, (swarm, dim))
    pbest, pval = x.copy(), np.full(swarm, np.inf)
    try:
        for i in range(swarm):
            pval[i] = ev(x[i])
        g = int(np.argmin(pval)); gbest, gval = pbest[g].copy(), pval[g]
        while True:
            r1, r2 = rng.random((swarm, dim)), rng.random((swarm, dim))
            v = w * v + c1 * r1 * (pbest - x) + c2 * r2 * (gbest - x)
            x = np.clip(x + v, 0, 1)
            for i in range(swarm):
                val = ev(x[i])
                if val < pval[i]:
                    pval[i], pbest[i] = val, x[i].copy()
                    if val < gval:
                        gval, gbest = val, x[i].copy()
    except BudgetExhausted:
        pass


def diff_evolution(ev, seed, dim=4, popsize=4):
    """Differential Evolution của SciPy (popsize*dim = 16 cá thể), strategy best1bin."""
    try:
        differential_evolution(lambda u: ev(u), bounds=[(0, 1)] * dim, strategy="best1bin",
                               popsize=popsize, mutation=(0.5, 1.0), recombination=0.7,
                               maxiter=10_000, tol=0, atol=0, polish=False, seed=seed, updating="immediate")
    except BudgetExhausted:
        pass


METHODS = {
    "Random": random_search,
    "Grid": grid_search,
    "GA": genetic_algorithm,
    "PSO": pso,
    "DE": diff_evolution,
}
STOCHASTIC = ["Random", "GA", "PSO", "DE"]
