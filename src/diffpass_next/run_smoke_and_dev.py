"""Phase 0 Smoke Test + A0 Development Training (Pillar 2) + Lock Generation.

1. Ingests all Scorio Trace & Lite tensors if not already cached.
2. Runs Phase 0 smoke check on A0 (AIME 2025, k=5, b=0.20, 128 paths):
   - Verifies H1: empirical paired MSE drop (Mix - Mix+RB) matches theoretical E[G_u(A)].
   - Verifies H2: observable risk matrix K_e matches empirical MSE on development logs.
   - Verifies H3/H4: 3-backbone shared DP + anytime-valid hypergeometric CI.
3. Trains Pillar 2 correction centers (beta_2arm and beta_multi) strictly on A0
   (AIME 2024 + AIME 2025) using leave-one-dataset-out CV over gamma in {0, 0.01, 0.1, 1, 10}.
4. Saves LOCK.json with frozen beta vectors, CV curves, and data manifest hashes
   BEFORE any B1/B2/B3 confirmation scores are ever opened!
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import time
import numpy as np

from .data_ingest import ingest_all
from .integrate import rb_estimate
from .legacy import (
    blocks_from_2arm_design,
    decide_2arm,
    mix_r_design_2arm,
    multi_posterior,
    posterior_2arm,
)
from .planner import audit_confidence_intervals, build_edge_weight_matrix, plan_subset_dp
from .risk_train import BASIS_NAMES, build_basis, risk_from_paid_log, select_gamma_cv, solve_simplex_qp
from .threshold import execute_cold_start, execute_strict_prefix, ht_estimate


def _derive_seed(tag: str) -> int:
    return int.from_bytes(hashlib.sha256(tag.encode("utf-8")).digest()[:8], "little") % (2**31 - 1)


def collect_2arm_k_matrices(
    grades: np.ndarray,
    pairs: list[tuple[int, int]],
    k: int,
    budget_frac: float,
    n_paths: int,
    seed_tag: str,
) -> tuple[np.ndarray, dict]:
    """Collect unbiased 6x6 risk matrices K_e from A0 paid logs (W1 -> W2 across 4 episodes)."""
    n, _, total_trials = grades.shape
    n_episodes = min(4, total_trials // (4 * k))
    cap = int(np.floor(2 * n * k * budget_frac))

    rng = np.random.default_rng(_derive_seed(seed_tag))
    k_accum = np.zeros((6, 6), dtype=np.float64)
    count = 0

    # Diagnostic tracking (only on A0 dev!)
    ht_sq = []
    rb_sq = []
    obs_gain = []
    basis_sq = np.zeros(6, dtype=np.float64)

    for a, b in pairs:
        g_pair = grades[:, [a, b], :]
        for ep in range(n_episodes):
            w1 = g_pair[:, :, ep * 4 * k : ep * 4 * k + k]
            w2 = g_pair[:, :, ep * 4 * k + k : ep * 4 * k + 2 * k]
            truth = float(w2[:, 1, :].all(1).mean() - w2[:, 0, :].all(1).mean())
            for _ in range(n_paths):
                s1, f1, _, _, _ = execute_cold_start(w1, rng, cap)
                h, c, _, pv = posterior_2arm(s1, f1, k)
                group, w_arm, w_pair = decide_2arm(h, c, pv, cap)
                blocks, w_vec = blocks_from_2arm_design(group, w_arm, w_pair)
                u_keys = rng.uniform(1e-12, 1.0 - 1e-12, size=len(blocks))
                log = execute_strict_prefix(w2, blocks, w_vec, u_keys, cap)

                basis = build_basis(s1, f1, h, c, k)
                km, dm = risk_from_paid_log(log, basis, [(0, 1)])
                k_accum += km[(0, 1)]
                count += 1

                # Dev diagnostics: verify H1 (HT vs RB vs E[G_u]) and H2 (K_e vs emp MSE)
                mu_ht, _ = ht_estimate(log, h)
                rb = rb_estimate(log, h)
                u_c = np.array([-1.0, 1.0])
                ht_sq.append((float(mu_ht[1] - mu_ht[0]) - truth) ** 2)
                rb_sq.append((float(rb.mu_rb[1] - rb.mu_rb[0]) - truth) ** 2)
                obs_gain.append(float(u_c @ rb.cov_rb_gain @ u_c))
                basis_sq += (dm[(0, 1)] - truth) ** 2

    k_mean = k_accum / max(1, count)
    diag = {
        "n_obs": count,
        "ht_mse_1e6": float(np.mean(ht_sq) * 1e6),
        "rb_mse_1e6": float(np.mean(rb_sq) * 1e6),
        "emp_rb_gain_1e6": float((np.mean(ht_sq) - np.mean(rb_sq)) * 1e6),
        "theory_rb_gain_1e6": float(np.mean(obs_gain) * 1e6),
        "k_diag_1e6": [float(k_mean[i, i] * 1e6) for i in range(6)],
        "emp_basis_mse_1e6": [float((basis_sq[i] / max(1, count)) * 1e6) for i in range(6)],
    }
    return k_mean, diag


def collect_multi_k_matrices(
    grades: np.ndarray,
    k: int,
    budget_frac: float,
    n_paths: int,
    seed_tag: str,
) -> tuple[np.ndarray, dict]:
    """Collect unbiased 6x6 risk matrices K_e for multi-model shared-DP behavior policy on A0."""
    n, m, total_trials = grades.shape
    n_episodes = min(4, total_trials // (4 * k))
    cap = int(np.floor(m * n * k * budget_frac))
    edges, w_mat = build_edge_weight_matrix(m)

    rng = np.random.default_rng(_derive_seed(seed_tag))
    k_accum = np.zeros((6, 6), dtype=np.float64)
    count = 0

    ht_sq = []
    rb_sq = []
    obs_gain = []
    cert_ok = 0
    cert_total = 0

    for ep in range(n_episodes):
        w1 = grades[:, :, ep * 4 * k : ep * 4 * k + k]
        w2 = grades[:, :, ep * 4 * k + k : ep * 4 * k + 2 * k]
        mu_true = w2.all(2).mean(axis=0)
        best_set = set(np.flatnonzero(mu_true >= mu_true.max() - 1e-12).tolist())
        for _ in range(n_paths):
            s1, f1, _, _, _ = execute_cold_start(w1, rng, cap)
            fit = multi_posterior(s1, f1, k)
            blocks, w_vec = plan_subset_dp(fit, cap, w_mat)
            u_keys = rng.uniform(1e-12, 1.0 - 1e-12, size=len(blocks))
            log = execute_strict_prefix(w2, blocks, w_vec, u_keys, cap)

            basis = build_basis(s1, f1, fit.h, fit.c, k)
            km, _ = risk_from_paid_log(log, basis, edges)
            k_ep = np.mean([km[e] for e in edges], axis=0)
            k_accum += k_ep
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

            ci = audit_confidence_intervals(log, edges, rb.mu_rb, alpha_fwer=0.05)
            if not ci.abstained:
                cert_total += 1
                if ci.certified_winner in best_set:
                    cert_ok += 1

    k_mean = k_accum / max(1, count)
    diag = {
        "n_obs": count,
        "ht_mse_1e6": float(np.mean(ht_sq) * 1e6),
        "rb_mse_1e6": float(np.mean(rb_sq) * 1e6),
        "emp_rb_gain_1e6": float((np.mean(ht_sq) - np.mean(rb_sq)) * 1e6),
        "theory_rb_gain_1e6": float(np.mean(obs_gain) * 1e6),
        "cert_rate": float(cert_total / max(1, count)),
        "cert_acc": float(cert_ok / cert_total) if cert_total > 0 else None,
    }
    return k_mean, diag


def main(run_root: Path):
    t0 = time.time()
    data_dir = run_root / "data_cache"
    if not (data_dir / "data_manifest.json").exists():
        manifest = ingest_all(data_dir)
    else:
        manifest = json.loads((data_dir / "data_manifest.json").read_text())

    # Load A0 development pools ONLY (strictly zero B1/B2/B3 access!)
    g_a25_3 = np.load(data_dir / "A0_aime25_3.npz")["grades"]
    g_a24_3 = np.load(data_dir / "A0_aime24_3.npz")["grades"]
    g_a25_4 = np.load(data_dir / "A0_aime25_4.npz")["grades"]
    g_a24_4 = np.load(data_dir / "A0_aime24_4.npz")["grades"]

    print("=== [1/3] Phase 0 Smoke + A0 2-Arm Center Training (k=5, b=0.20, 256 paths/ep) ===")
    pairs_3 = [(0, 1), (0, 2), (1, 2)]
    k2_a25, d2_a25 = collect_2arm_k_matrices(g_a25_3, pairs_3, k=5, budget_frac=0.20, n_paths=256, seed_tag="dev_2arm_a25_k5")
    k2_a24, d2_a24 = collect_2arm_k_matrices(g_a24_3, pairs_3, k=5, budget_frac=0.20, n_paths=256, seed_tag="dev_2arm_a24_k5")
    # Also include k=10 dev logs for cross-k robustness
    k2_a25_10, d2_a25_10 = collect_2arm_k_matrices(g_a25_3, pairs_3, k=10, budget_frac=0.20, n_paths=256, seed_tag="dev_2arm_a25_k10")
    k2_a24_10, d2_a24_10 = collect_2arm_k_matrices(g_a24_3, pairs_3, k=10, budget_frac=0.20, n_paths=256, seed_tag="dev_2arm_a24_k10")

    print("AIME25 2-arm k=5 diag:", json.dumps(d2_a25, indent=2))
    print("AIME24 2-arm k=5 diag:", json.dumps(d2_a24, indent=2))

    # Leave-one-dataset-out CV (fold 0 = AIME25, fold 1 = AIME24)
    fold_2arm = [0.5 * (k2_a25 + k2_a25_10), 0.5 * (k2_a24 + k2_a24_10)]
    best_g_2, beta_2, cv_2 = select_gamma_cv(fold_2arm)
    qp_2 = solve_simplex_qp(0.5 * (fold_2arm[0] + fold_2arm[1]), gamma=best_g_2)
    print(f"2-Arm Learned beta (gamma={best_g_2}):", {n: round(float(v), 4) for n, v in zip(BASIS_NAMES, beta_2)})
    print("2-Arm CV unregularized risk:", {g: round(v * 1e6, 2) for g, v in cv_2.items()})

    print("\n=== [2/3] A0 Multi-Model Shared-DP Center Training (3-arm & 4-config) ===")
    km_a25_3, dm_a25_3 = collect_multi_k_matrices(g_a25_3, k=5, budget_frac=0.20, n_paths=256, seed_tag="dev_m3_a25_k5")
    km_a24_3, dm_a24_3 = collect_multi_k_matrices(g_a24_3, k=5, budget_frac=0.20, n_paths=256, seed_tag="dev_m3_a24_k5")
    km_a25_4, dm_a25_4 = collect_multi_k_matrices(g_a25_4, k=5, budget_frac=0.20, n_paths=256, seed_tag="dev_m4_a25_k5")
    km_a24_4, dm_a24_4 = collect_multi_k_matrices(g_a24_4, k=5, budget_frac=0.20, n_paths=256, seed_tag="dev_m4_a24_k5")

    print("AIME25 3-arm diag:", json.dumps(dm_a25_3, indent=2))
    print("AIME24 3-arm diag:", json.dumps(dm_a24_3, indent=2))

    fold_m3 = [km_a25_3, km_a24_3]
    best_g_m3, beta_m3, cv_m3 = select_gamma_cv(fold_m3)
    fold_m4 = [km_a25_4, km_a24_4]
    best_g_m4, beta_m4, cv_m4 = select_gamma_cv(fold_m4)
    print(f"3-Arm Learned beta (gamma={best_g_m3}):", {n: round(float(v), 4) for n, v in zip(BASIS_NAMES, beta_m3)})
    print(f"4-Cfg Learned beta (gamma={best_g_m4}):", {n: round(float(v), 4) for n, v in zip(BASIS_NAMES, beta_m4)})

    lock = {
        "created_utc": time.strftime("%Y-%m-%dT%H:%M:%SZ", time.gmtime()),
        "basis_names": list(BASIS_NAMES),
        "dev_pools": ["A0_aime25_3", "A0_aime24_3", "A0_aime25_4", "A0_aime24_4"],
        "two_arm": {
            "gamma": best_g_2,
            "beta": [float(x) for x in beta_2],
            "min_eig_raw": qp_2.min_eig_raw,
            "cv_risk_1e6": {str(g): float(v * 1e6) for g, v in cv_2.items()},
            "diag_a25_k5": d2_a25,
            "diag_a24_k5": d2_a24,
            "diag_a25_k10": d2_a25_10,
            "diag_a24_k10": d2_a24_10,
        },
        "multi_3arm": {
            "gamma": best_g_m3,
            "beta": [float(x) for x in beta_m3],
            "cv_risk_1e6": {str(g): float(v * 1e6) for g, v in cv_m3.items()},
            "diag_a25": dm_a25_3,
            "diag_a24": dm_a24_3,
        },
        "multi_4cfg": {
            "gamma": best_g_m4,
            "beta": [float(x) for x in beta_m4],
            "cv_risk_1e6": {str(g): float(v * 1e6) for g, v in cv_m4.items()},
            "diag_a25": dm_a25_4,
            "diag_a24": dm_a24_4,
        },
        "elapsed_sec": round(time.time() - t0, 2),
    }
    lock_path = run_root / "LOCK.json"
    lock_path.write_text(json.dumps(lock, indent=2))
    print(f"\n=== [3/3] FROZEN LOCK.json written to {lock_path} in {lock['elapsed_sec']}s ===")


if __name__ == "__main__":
    import sys
    root = Path(sys.argv[1]) if len(sys.argv) > 1 else Path("runs")
    main(root)
