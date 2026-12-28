"""Pillar 2: Learning correction centers directly from partially observed paid logs.

Computes the observable 6x6 unbiased risk matrix K_e(A) purely from PaidLog and
the 6 interpretable history basis centers B_{ia,:} (ZERO ground-truth labels!).
Solves the regularized simplex QP min_{beta in Delta^5} beta^T (R + xi I) beta + gamma ||beta - e1||^2.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np
from scipy.optimize import minimize

from .integrate import rb_moments
from .threshold import PaidLog


BASIS_NAMES = ("h", "zero", "seen_h", "shrink_1md", "sqrt_h", "h_bar")


def build_basis(
    s_prev: np.ndarray,
    f_prev: np.ndarray,
    h: np.ndarray,
    c: np.ndarray,
    k: int,
) -> np.ndarray:
    """Construct the 6 interpretable center columns B_{ia,:} from paid prior-window history.

    Shape: (N, M, 6).
    Columns: [h, 0, seen*h, (1-d)*h, sqrt(h), mean_i(h_a)].
    """
    n, m = h.shape
    resolved = ((f_prev == 1) | (s_prev == k)).astype(np.float64)
    seen = ((s_prev + f_prev) > 0).astype(np.float64)
    d = float(resolved.mean())
    h_bar = np.broadcast_to(h.mean(axis=0, keepdims=True), (n, m))

    basis = np.empty((n, m, 6), dtype=np.float64)
    basis[:, :, 0] = h
    basis[:, :, 1] = 0.0
    basis[:, :, 2] = seen * h
    basis[:, :, 3] = (1.0 - d) * h
    basis[:, :, 4] = np.sqrt(np.maximum(0.0, h))
    basis[:, :, 5] = h_bar
    return basis


def risk_from_paid_log(
    log: PaidLog,
    basis: np.ndarray,
    edges: list[tuple[int, int]],
    merge: bool = False,
) -> tuple[dict[tuple[int, int], np.ndarray], dict[tuple[int, int], np.ndarray]]:
    """Compute observable 6x6 unbiased risk matrix K_e(A) and 6-dim RB estimates D_rb_e(A) per edge.

    STRICT INFORMATION BOUNDARY: takes ONLY PaidLog and frozen basis (N, M, 6).
    Never accesses truth, full cost vectors, or unpaid outcomes.

    Returns (K_by_edge, D_rb_by_edge) where:
        K_by_edge[(a, b)] has shape (6, 6)
        D_rb_by_edge[(a, b)] has shape (6,)
    """
    n, m, k = log.n_tasks, log.n_arms, log.k
    l_dim = basis.shape[2]

    if log.boundary is None:
        # Full census: exact zero risk matrix, exact true difference on all 6 bases!
        y_all = (log.s_paid == k).astype(np.float64).mean(axis=0)
        k_map = {e: np.zeros((l_dim, l_dim), dtype=np.float64) for e in edges}
        d_map = {e: np.full(l_dim, y_all[e[1]] - y_all[e[0]], dtype=np.float64) for e in edges}
        return k_map, d_map

    merge_indices = None
    if merge:
        in_s = np.zeros(len(log.blocks), dtype=bool)
        in_s[log.completed] = True
        r_bal = log.balance_before_q
        d_set = [
            l for l in range(len(log.blocks))
            if (not in_s[l]) and (len(log.blocks[l][1]) > r_bal)
        ]
        if log.boundary in d_set and len(d_set) > 1:
            merge_indices = np.asarray(d_set, dtype=np.int32)

    t_nodes, prob_w, a_weights, v_coeff, _ = rb_moments(
        log.weights, log.completed, log.boundary, merge_indices=merge_indices
    )
    scale = float(log.weights.max())
    w_s = log.weights[log.completed] / scale
    f_s = np.minimum(1.0, w_s[:, None] * t_nodes[None, :]) if len(w_s) > 0 else np.empty((0, len(t_nodes)))
    inv_f = 1.0 / f_s if len(w_s) > 0 else np.empty((0, len(t_nodes)))

    k_map: dict[tuple[int, int], np.ndarray] = {}
    d_map: dict[tuple[int, int], np.ndarray] = {}

    for a, b in edges:
        # Base term: sum_i (B_{ib,:} - B_{ia,:}) -> shape (L,)
        base_e = (basis[:, b, :] - basis[:, a, :]).sum(axis=0)
        # Per-completed-block residual vector v_{je} -> shape (|S|, L)
        v_mat = np.zeros((len(log.completed), l_dim), dtype=np.float64)
        for pos, idx in enumerate(log.completed):
            task_i, arm_tuple = log.blocks[idx]
            if a in arm_tuple:
                y_ia = 1.0 if log.s_paid[task_i, a] == k else 0.0
                v_mat[pos] -= (y_ia - basis[task_i, a, :])
            if b in arm_tuple:
                y_ib = 1.0 if log.s_paid[task_i, b] == k else 0.0
                v_mat[pos] += (y_ib - basis[task_i, b, :])

        d_rb = (base_e + (a_weights[:, None] * v_mat).sum(axis=0)) / n
        if len(w_s) > 0:
            # D_e(t) -> shape (L, n_nodes)
            d_t = (base_e[:, None] + v_mat.T @ inv_f) / n
            diff_t = d_t - d_rb[:, None]
            cov_d = (diff_t * prob_w[None, :]) @ diff_t.T
            e_v = ((v_mat * v_coeff[:, None]).T @ v_mat) / (n * n)
            k_e = e_v - cov_d
        else:
            k_e = np.zeros((l_dim, l_dim), dtype=np.float64)

        k_map[(a, b)] = 0.5 * (k_e + k_e.T)
        d_map[(a, b)] = d_rb

    return k_map, d_map


@dataclass(frozen=True)
class QPResult:
    beta: np.ndarray
    loss: float
    min_eig_raw: float
    success: bool
    gamma: float


def solve_simplex_qp(k_bar: np.ndarray, gamma: float = 0.1) -> QPResult:
    """Solve min_{beta in Delta^{L-1}} beta^T (R + xi I) beta + gamma ||beta - e1||_2^2."""
    l_dim = k_bar.shape[0]
    k_s = 0.5 * (k_bar + k_bar.T)
    e1 = np.zeros(l_dim, dtype=np.float64)
    e1[0] = 1.0

    frob = float(np.linalg.norm(k_s, ord="fro"))
    if frob <= 1e-15 or not np.all(np.isfinite(k_s)):
        return QPResult(beta=e1, loss=0.0, min_eig_raw=0.0, success=True, gamma=gamma)

    s_scale = max(1e-12, frob / float(l_dim))
    r_mat = k_s / s_scale
    eigs = np.linalg.eigvalsh(r_mat)
    min_eig = float(eigs[0])
    xi = max(0.0, -min_eig) + 1e-8
    q_mat = r_mat + xi * np.eye(l_dim)

    def fun(beta: np.ndarray) -> float:
        d = beta - e1
        return float(beta @ q_mat @ beta + gamma * (d @ d))

    def jac(beta: np.ndarray) -> np.ndarray:
        return 2.0 * (q_mat @ beta) + 2.0 * gamma * (beta - e1)

    bounds = [(0.0, 1.0)] * l_dim
    cons = {"type": "eq", "fun": lambda x: np.sum(x) - 1.0, "jac": lambda x: np.ones(l_dim)}

    best_x = e1.copy()
    best_f = fun(best_x)
    best_ok = True
    for x0 in (np.full(l_dim, 1.0 / l_dim), e1.copy()):
        res = minimize(
            fun,
            x0,
            jac=jac,
            method="SLSQP",
            bounds=bounds,
            constraints=cons,
            options={"ftol": 1e-12, "maxiter": 2000},
        )
        if res.success and res.fun < best_f - 1e-14:
            best_x = np.clip(res.x, 0.0, 1.0)
            best_x /= best_x.sum()
            best_f = float(res.fun)
            best_ok = True

    return QPResult(beta=best_x, loss=best_f, min_eig_raw=min_eig, success=best_ok, gamma=gamma)


def select_gamma_cv(
    k_by_fold: list[np.ndarray],
    gammas: tuple[float, ...] = (0.0, 0.01, 0.1, 1.0, 10.0),
) -> tuple[float, np.ndarray, dict[float, float]]:
    """Leave-one-fold-out selection of gamma using UNREGULARIZED held-out risk beta^T K_val beta."""
    n_folds = len(k_by_fold)
    if n_folds < 2:
        k_all = np.mean(k_by_fold, axis=0)
        res = solve_simplex_qp(k_all, gamma=0.1)
        return 0.1, res.beta, {0.1: float(res.beta @ k_all @ res.beta)}

    cv_scores: dict[float, float] = {}
    for g in gammas:
        val_risks = []
        for i in range(n_folds):
            k_train = np.mean([k_by_fold[j] for j in range(n_folds) if j != i], axis=0)
            k_val = k_by_fold[i]
            beta_i = solve_simplex_qp(k_train, gamma=g).beta
            val_risks.append(float(beta_i @ k_val @ beta_i))
        cv_scores[g] = float(np.mean(val_risks))

    # Pick lowest unregularized val risk; break ties toward larger gamma (closer to e1)
    best_g = min(gammas, key=lambda g: (round(cv_scores[g], 12), -g))
    k_all = np.mean(k_by_fold, axis=0)
    final_beta = solve_simplex_qp(k_all, gamma=best_g).beta
    return best_g, final_beta, cv_scores
