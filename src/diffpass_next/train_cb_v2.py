"""v2 A0 Development Training (Pillar 2 with seen_h basis) + Correlated-Block Confirmation."""

from __future__ import annotations

import hashlib
import json
import math
from pathlib import Path
import time
import numpy as np

from .integrate import rb_estimate
from .legacy import multi_posterior, posterior_2arm
from .planner import build_edge_weight_matrix, plan_correlated_blocks
from .risk_train import BASIS_NAMES, build_basis, risk_from_paid_log, select_gamma_cv, solve_simplex_qp
from .threshold import execute_cold_start, execute_strict_prefix, ht_estimate


def _derive_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little") % (2**31 - 1)


def collect_cb_k(
    grades: np.ndarray,
    k: int,
    budget_frac: float,
    alpha: float,
    n_paths: int,
    seed_tag: str,
) -> tuple[np.ndarray, dict]:
    """Collect 6x6 observable risk matrices K_e for Correlated-Block (alpha) policy on A0."""
    n, m, total_trials = grades.shape
    n_episodes = min(4, total_trials // (4 * k))
    cap = int(math.floor(m * n * k * budget_frac))
    edges, w_mat = build_edge_weight_matrix(m)
    rng = np.random.default_rng(_derive_seed(seed_tag))

    k_accum = np.zeros((6, 6), dtype=np.float64)
    count = 0
    ht_sq, rb_sq, obs_gain = [], [], []
    basis_sq = np.zeros(6, dtype=np.float64)

    for ep in range(n_episodes):
        w1 = grades[:, :, ep * 4 * k : ep * 4 * k + k]
        w2 = grades[:, :, ep * 4 * k + k : ep * 4 * k + 2 * k]
        mu_true = w2.all(2).mean(axis=0)
        for _ in range(n_paths):
            s1, f1, _, _, _ = execute_cold_start(w1, rng, cap)
            fit = multi_posterior(s1, f1, k)
            blocks, w_vec = plan_correlated_blocks(fit, w_mat, alpha=alpha)
            u_keys = rng.uniform(1e-12, 1.0 - 1e-12, size=len(blocks))
            log = execute_strict_prefix(w2, blocks, w_vec, u_keys, cap)

            basis = build_basis(s1, f1, fit.h, fit.c, k)
            km, dm = risk_from_paid_log(log, basis, edges)
            k_accum += np.mean([km[e] for e in edges], axis=0)
            count += 1

            mu_ht, _ = ht_estimate(log, fit.h)
            rb = rb_estimate(log, fit.h)
            for a, b in edges:
                truth_e = float(mu_true[b] - mu_true[a])
                u_c = np.zeros(m)
                u_c[a] = -1.0
                u_c[b] = 1.0
                ht_sq.append((float(mu_ht[b] - mu_ht[a]) - truth_e) ** 2)
                rb_sq.append((float(rb.mu_rb[b] - rb.mu_rb[a]) - truth_e) ** 2)
                obs_gain.append(float(u_c @ rb.cov_rb_gain @ u_c))
                basis_sq += (dm[(a, b)] - truth_e) ** 2

    k_mean = k_accum / max(1, count)
    n_edge_obs = max(1, count * len(edges))
    return k_mean, {
        "n_obs": count,
        "ht_mse_1e6": float(np.mean(ht_sq) * 1e6),
        "rb_mse_1e6": float(np.mean(rb_sq) * 1e6),
        "emp_rb_gain_1e6": float((np.mean(ht_sq) - np.mean(rb_sq)) * 1e6),
        "theory_rb_gain_1e6": float(np.mean(obs_gain) * 1e6),
        "k_diag_1e6": [round(float(k_mean[i, i] * 1e6), 1) for i in range(6)],
        "emp_basis_mse_1e6": [round(float((basis_sq[i] / n_edge_obs) * 1e6), 1) for i in range(6)],
    }


def main(run_root: Path):
    t0 = time.time()
    data_dir = run_root / "data_cache"
    g25_3 = np.load(data_dir / "A0_aime25_3.npz")["grades"]
    g24_3 = np.load(data_dir / "A0_aime24_3.npz")["grades"]
    g25_4 = np.load(data_dir / "A0_aime25_4.npz")["grades"]
    g24_4 = np.load(data_dir / "A0_aime24_4.npz")["grades"]

    alpha = 0.5
    # 2-arm CB (avg over 3 pairs on AIME25 and AIME24)
    k2_25 = np.mean([collect_cb_k(g25_3[:, [a, b], :], 5, 0.20, alpha, 256, f"cb2_a25_{a}{b}")[0] for a, b in [(0,1),(0,2),(1,2)]], axis=0)
    k2_24 = np.mean([collect_cb_k(g24_3[:, [a, b], :], 5, 0.20, alpha, 256, f"cb2_a24_{a}{b}")[0] for a, b in [(0,1),(0,2),(1,2)]], axis=0)
    g2, beta2, cv2 = select_gamma_cv([k2_25, k2_24])
    print(f"CB 2-arm (alpha={alpha}, gamma={g2}) beta:", {n: round(float(v), 4) for n, v in zip(BASIS_NAMES, beta2)})
    print("  K_diag AIME25:", [round(float(k2_25[i,i]*1e6), 1) for i in range(6)])
    print("  K_diag AIME24:", [round(float(k2_24[i,i]*1e6), 1) for i in range(6)])

    # 3-arm CB
    k3_25, d3_25 = collect_cb_k(g25_3, 5, 0.20, alpha, 256, "cb3_a25")
    k3_24, d3_24 = collect_cb_k(g24_3, 5, 0.20, alpha, 256, "cb3_a24")
    g3, beta3, cv3 = select_gamma_cv([k3_25, k3_24])
    print(f"CB 3-arm (alpha={alpha}, gamma={g3}) beta:", {n: round(float(v), 4) for n, v in zip(BASIS_NAMES, beta3)})
    print("  3-arm A25 diag:", d3_25)

    # 4-cfg CB
    k4_25, d4_25 = collect_cb_k(g25_4, 5, 0.20, alpha, 256, "cb4_a25")
    k4_24, d4_24 = collect_cb_k(g24_4, 5, 0.20, alpha, 256, "cb4_a24")
    g4, beta4, cv4 = select_gamma_cv([k4_25, k4_24])
    print(f"CB 4-cfg (alpha={alpha}, gamma={g4}) beta:", {n: round(float(v), 4) for n, v in zip(BASIS_NAMES, beta4)})

    lock_v2 = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "alpha": alpha,
        "basis_names": list(BASIS_NAMES),
        "cb_2arm": {"gamma": g2, "beta": [float(x) for x in beta2], "cv_1e6": {str(k): float(v*1e6) for k, v in cv2.items()}},
        "cb_3arm": {"gamma": g3, "beta": [float(x) for x in beta3], "cv_1e6": {str(k): float(v*1e6) for k, v in cv3.items()}, "diag_a25": d3_25, "diag_a24": d3_24},
        "cb_4cfg": {"gamma": g4, "beta": [float(x) for x in beta4], "cv_1e6": {str(k): float(v*1e6) for k, v in cv4.items()}, "diag_a25": d4_25, "diag_a24": d4_24},
        "elapsed_sec": round(time.time() - t0, 2),
    }
    (run_root / "LOCK_v2.json").write_text(json.dumps(lock_v2, indent=2))
    print(f"Wrote LOCK_v2.json in {lock_v2['elapsed_sec']}s")


if __name__ == "__main__":
    import sys
    main(Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs"))
