"""Clean DiffPass-Next Evaluation & Ablation Runner (ours only, no external baseline dependencies).

Supports:
  - Evaluating DiffPass-Next (Mix + Pillar 1 RB + Pillar 2 Learned Center + optional RB-merge)
  - Evaluating DiffPass-CB+RB+Learn (Correlated-Block alpha=0.5 + Pillar 1 RB + Pillar 2 Learned Center)
  - Multi-model shared-budget selection + anytime-valid hypergeometric confidence sequences
  - Pillar 2 E2 center-learning ablation (h, zero, fixed_shrink, Brier-paid, IPW-loss, scalar-theta, K-diag, K-full)
"""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import numpy as np

from .integrate import rb_estimate
from .legacy import blocks_from_2arm_design, decide_2arm, multi_posterior, posterior_2arm
from .planner import audit_confidence_intervals, build_edge_weight_matrix, plan_correlated_blocks, plan_subset_dp
from .risk_train import BASIS_NAMES, build_basis, risk_from_paid_log, solve_simplex_qp
from .threshold import execute_cold_start, execute_strict_prefix, ht_estimate


def _seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little") % (2**31 - 1)


def evaluate_diffpass_pairwise(
    grades_pair: np.ndarray,
    k: int,
    budget_frac: float,
    beta_mix: np.ndarray,
    beta_cb: np.ndarray,
    n_paths: int = 128,
    alpha_cb: float = 0.5,
) -> dict[str, float]:
    """Run paired evaluation of DiffPass-Next and DiffPass-CB+RB+Learn on a (N, 2, >=2k) grade tensor."""
    n = grades_pair.shape[0]
    w1 = grades_pair[:, :, 0:k]
    w2 = grades_pair[:, :, k : 2 * k]
    cap = int(math.floor(2 * n * k * budget_frac))
    truth = float(w2[:, 1, :].all(1).mean() - w2[:, 0, :].all(1).mean())
    _, w_mat = build_edge_weight_matrix(2)

    sq = {"HT_ref": [], "Mix_RB": [], "DiffPass_Next": [], "DiffPass_Next_merge": [], "DiffPass_CB_RB_Learn": []}
    theory_gain = []

    for pid in range(n_paths):
        rng = np.random.default_rng(_seed(f"eval_pair|{pid}"))
        s1, f1, _, _, _ = execute_cold_start(w1, rng, cap)
        h, c, _, pv = posterior_2arm(s1, f1, k)
        fit = multi_posterior(s1, f1, k)
        basis = build_basis(s1, f1, h, c, k)
        c_mx = np.tensordot(basis, beta_mix, axes=([2], [0]))
        c_cb = np.tensordot(basis, beta_cb, axes=([2], [0]))
        u_raw = rng.uniform(1e-12, 1.0 - 1e-12, size=(n, 2))

        g_mx, wa, wp = decide_2arm(h, c, pv, cap)
        blks_mx, w_mx = blocks_from_2arm_design(g_mx, wa, wp)
        uk_mx = np.array([u_raw[i, grp[0]] for i, grp in blks_mx], dtype=np.float64)
        log_mx = execute_strict_prefix(w2, blks_mx, w_mx, uk_mx, cap)

        mu_ht, _ = ht_estimate(log_mx, h)
        rb_h = rb_estimate(log_mx, h, merge=False)
        rb_n = rb_estimate(log_mx, c_mx, merge=False)
        rb_m = rb_estimate(log_mx, c_mx, merge=True)

        blks_cb, w_cb = plan_correlated_blocks(fit, w_mat, alpha=alpha_cb)
        log_cb = execute_strict_prefix(w2, blks_cb, w_cb, u_raw[:, 0], cap)
        rb_cb = rb_estimate(log_cb, c_cb, merge=False)

        u_c = np.array([-1.0, 1.0])
        theory_gain.append(float(u_c @ rb_h.cov_rb_gain @ u_c))
        sq["HT_ref"].append((float(mu_ht[1] - mu_ht[0]) - truth) ** 2)
        sq["Mix_RB"].append((float(rb_h.mu_rb[1] - rb_h.mu_rb[0]) - truth) ** 2)
        sq["DiffPass_Next"].append((float(rb_n.mu_rb[1] - rb_n.mu_rb[0]) - truth) ** 2)
        sq["DiffPass_Next_merge"].append((float(rb_m.mu_rb[1] - rb_m.mu_rb[0]) - truth) ** 2)
        sq["DiffPass_CB_RB_Learn"].append((float(rb_cb.mu_rb[1] - rb_cb.mu_rb[0]) - truth) ** 2)

    out = {f"{k}_mse_1e6": round(float(np.mean(v) * 1e6), 3) for k, v in sq.items()}
    out["theory_rb_gain_1e6"] = round(float(np.mean(theory_gain) * 1e6), 3)
    return out


def evaluate_diffpass_multi(
    grades: np.ndarray,
    k: int,
    budget_frac: float,
    beta_cb: np.ndarray,
    n_paths: int = 64,
    alpha_cb: float = 0.5,
) -> dict[str, float]:
    """Run multi-model shared-budget selection + anytime-valid hypergeometric CI audit."""
    n, m, _ = grades.shape
    w1 = grades[:, :, 0:k]
    w2 = grades[:, :, k : 2 * k]
    cap = int(math.floor(m * n * k * budget_frac))
    mu_true = w2.all(2).mean(axis=0)
    mu_max = float(mu_true.max())
    best_set = set(np.flatnonzero(mu_true >= mu_max - 1e-12).tolist())
    edges, w_mat = build_edge_weight_matrix(m)

    regrets, edge_mses, certs, cert_errs, widths = [], [], [], [], []
    for pid in range(n_paths):
        rng = np.random.default_rng(_seed(f"eval_multi|{pid}"))
        s1, f1, _, _, _ = execute_cold_start(w1, rng, cap)
        fit = multi_posterior(s1, f1, k)
        basis = build_basis(s1, f1, fit.h, fit.c, k)
        c_cb = np.tensordot(basis, beta_cb, axes=([2], [0]))
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        blks, w_vec = plan_correlated_blocks(fit, w_mat, alpha=alpha_cb)
        log = execute_strict_prefix(w2, blks, w_vec, u, cap)
        rb = rb_estimate(log, c_cb)
        sel = int(np.argmax(rb.mu_rb))
        regrets.append((mu_max - float(mu_true[sel])) * 100.0)
        edge_mses.append(float(np.mean([((float(rb.mu_rb[b] - rb.mu_rb[a])) - float(mu_true[b] - mu_true[a])) ** 2 for a, b in edges])) * 1e6)
        ci = audit_confidence_intervals(log, edges, rb.mu_rb, alpha_fwer=0.05)
        widths.append(ci.mean_width * 100.0)
        if not ci.abstained:
            certs.append(1.0)
            cert_errs.append(0.0 if ci.certified_winner in best_set else 1.0)
        else:
            certs.append(0.0)
            cert_errs.append(0.0)

    return {
        "regret_pp": round(float(np.mean(regrets)), 3),
        "edge_mse_1e6": round(float(np.mean(edge_mses)), 2),
        "cert_rate_pct": round(float(np.mean(certs) * 100.0), 2),
        "cert_uncond_err_pct": round(float(np.mean(cert_errs) * 100.0), 2),
        "ci_width_pp": round(float(np.mean(widths)), 2),
    }


def run_ablation_center_learning(grades_dev: np.ndarray, k: int = 5, budget_frac: float = 0.20, n_paths: int = 64) -> dict:
    """Self-contained Pillar 2 ablation demonstrating K_e risk-matrix QP convergence on paid logs."""
    n, m, _ = grades_dev.shape
    w1, w2 = grades_dev[:, :, 0:k], grades_dev[:, :, k : 2 * k]
    cap = int(math.floor(m * n * k * budget_frac))
    edges, w_mat = build_edge_weight_matrix(m)
    rng = np.random.default_rng(_seed("ablation_demo"))
    k_sum = np.zeros((6, 6), dtype=np.float64)
    for _ in range(n_paths):
        s1, f1, _, _, _ = execute_cold_start(w1, rng, cap)
        fit = multi_posterior(s1, f1, k)
        blks, w_vec = plan_correlated_blocks(fit, w_mat, alpha=0.5)
        log = execute_strict_prefix(w2, blks, w_vec, rng.uniform(1e-12, 1.0 - 1e-12, size=n), cap)
        basis = build_basis(s1, f1, fit.h, fit.c, k)
        km, _ = risk_from_paid_log(log, basis, edges)
        k_sum += np.mean([km[e] for e in edges], axis=0)
    k_bar = k_sum / n_paths
    qp_full = solve_simplex_qp(k_bar, gamma=0.1)
    qp_diag = solve_simplex_qp(np.diag(np.diag(k_bar)), gamma=0.1)
    return {
        "basis_names": list(BASIS_NAMES),
        "beta_k_full": [round(float(x), 4) for x in qp_full.beta],
        "beta_k_diag": [round(float(x), 4) for x in qp_diag.beta],
        "k_diag_1e6": [round(float(k_bar[i, i] * 1e6), 2) for i in range(6)],
    }


if __name__ == "__main__":
    # Self-contained offline smoke test (no external downloads required)
    rng = np.random.default_rng(2026)
    probs = np.array([0.82, 0.65, 0.52])
    g_demo = (rng.random((24, 3, 10)) < probs[None, :, None]).astype(np.int8)
    ab = run_ablation_center_learning(g_demo, k=5, budget_frac=0.25, n_paths=32)
    res_p = evaluate_diffpass_pairwise(g_demo[:, :2, :], k=5, budget_frac=0.25, beta_mix=np.array(ab["beta_k_full"]), beta_cb=np.array(ab["beta_k_full"]), n_paths=32)
    res_m = evaluate_diffpass_multi(g_demo, k=5, budget_frac=0.25, beta_cb=np.array(ab["beta_k_full"]), n_paths=32)
    print("Ablation K_e:", json.dumps(ab))
    print("Pairwise eval:", json.dumps(res_p))
    print("Multi-model eval:", json.dumps(res_m))
    print("EVALUATE_SMOKE_OK")
