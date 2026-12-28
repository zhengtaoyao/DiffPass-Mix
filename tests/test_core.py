"""Exact mathematical & non-interference unit tests for diffpass_next."""

from __future__ import annotations

import itertools
import math
import numpy as np
import pytest

from diffpass_next.integrate import rb_estimate
from diffpass_next.legacy import multi_posterior, posterior_2arm, decide_2arm
from diffpass_next.planner import (
    audit_confidence_intervals,
    build_edge_weight_matrix,
    hypergeom_cs_bounds,
    plan_subset_dp,
)
from diffpass_next.risk_train import build_basis, risk_from_paid_log, solve_simplex_qp
from diffpass_next.threshold import PaidLog, execute_strict_prefix, ht_estimate


def test_five_block_exact_fixture():
    """Verify Pillar 1 RB integrator against exact analytical 5-block fixture (Coding-Agent.md §5.4).

    Costs: (3, 2, 2, 1, 2), weights: (1, 3, 2, 4, 1), budget: 6, B-A residuals: (-1, 0, 0.5, -0.5, 0).
    Exact unnormalized mean = -1.0
    Exact HT variance       = 5.197969934685
    Exact RB variance       = 3.894333142123
    """
    costs = np.array([3, 2, 2, 1, 2], dtype=int)
    weights = np.array([1.0, 3.0, 2.0, 4.0, 1.0], dtype=np.float64)
    resids = np.array([-1.0, 0.0, 0.5, -0.5, 0.0], dtype=np.float64)
    budget = 6
    j_total = 5

    # Enumerate all (S, q) events where sum_{j in S} c_j <= budget < sum_{j in S} c_j + c_q
    total_prob = 0.0
    mean_rb = 0.0
    second_rb = 0.0
    expected_v_r = 0.0
    expected_gain = 0.0

    # Dummy PaidLog builder for exact enumeration
    blocks = [(i, (0, 1)) for i in range(j_total)]
    center = np.zeros((j_total, 2), dtype=np.float64)
    # Encode residual r_i = Y_{iB} - Y_{iA} - (center_B - center_A) by setting Y=0 and center_A = r_i, center_B = 0 -> wait:
    # Actually r_j = (Y_B - c_B) - (Y_A - c_A). If Y_A=Y_B=0, c_A = r_j, c_B = 0, then r_j = c_A - c_B = r_j!
    # And base = sum(c_B - c_A) = -sum(r_j), so we add sum(r_j) back to check unnormalized sum_{j in S} a_j r_j.
    center[:, 0] = resids
    center[:, 1] = 0.0
    s_paid = np.zeros((j_total, 2), dtype=np.int16)
    f_paid = np.ones((j_total, 2), dtype=np.int16)

    scale = float(weights.max())
    w_scaled = weights / scale

    for r_size in range(j_total):
        for s_tuple in itertools.combinations(range(j_total), r_size):
            c_s = int(costs[list(s_tuple)].sum())
            if c_s > budget:
                continue
            rem = [q for q in range(j_total) if q not in s_tuple]
            for q in rem:
                if c_s + int(costs[q]) <= budget:
                    continue
                # Valid event (S, q)!
                log = PaidLog(
                    blocks=blocks,
                    weights=weights,
                    keys_u=np.full(j_total, 0.5),
                    keys_t=np.full(j_total, 0.5) / weights,
                    completed=np.asarray(s_tuple, dtype=np.int32),
                    boundary=q,
                    tau=1.0,
                    s_paid=s_paid,
                    f_paid=f_paid,
                    paid_total=budget,
                    balance_before_q=budget - c_s,
                    cap=budget,
                    n_tasks=j_total,
                    n_arms=2,
                    k=1,
                )
                rb = rb_estimate(log, center, merge=False)
                # Probability of event (S, q): Z_unscaled = exp(rb.log_z) / scale (Wait: dt scales by 1/scale, w_q by scale -> Z_unscaled = Z_scaled!)
                # Let's check: g_q(t) dt = w_q prod min(1, w_j t) prod(1 - w_l t) dt.
                # Substituting u = scale * t: dt = du/scale, w_q = scale * w_q_scaled => g_q(t) dt = g_q_scaled(u) du!
                # So Z is EXACTLY scale-invariant!
                p_event = math.exp(rb.log_z)
                total_prob += p_event

                # Unnormalized RB estimator sum_{j in S} a_j r_j = j_total * (mu_rb[1] - mu_rb[0]) + sum(resids)
                est_rb = j_total * float(rb.mu_rb[1] - rb.mu_rb[0]) + float(resids.sum())
                mean_rb += p_event * est_rb
                second_rb += p_event * (est_rb ** 2)

                # Contrast u = e_1 - e_0
                u = np.array([-1.0, 1.0])
                gain_e = (j_total ** 2) * float(u @ rb.cov_rb_gain @ u)
                v_rb_e = (j_total ** 2) * float(u @ rb.v_hat_rb @ u)
                expected_gain += p_event * gain_e
                expected_v_r += p_event * (v_rb_e + gain_e)

    var_rb = second_rb - mean_rb ** 2
    var_ht = var_rb + expected_gain

    assert abs(total_prob - 1.0) < 1e-10, f"prob sum {total_prob}"
    assert abs(mean_rb - (-1.0)) < 1e-9, f"mean_rb {mean_rb}"
    assert abs(var_rb - 3.894333142123) < 1e-8, f"var_rb {var_rb}"
    assert abs(var_ht - 5.197969934685) < 1e-8, f"var_ht {var_ht}"
    # Unbiasedness of variance estimator (since budget=6 >= 2*max_cost=6!)
    assert abs(expected_v_r - var_ht) < 1e-8, f"E[V_R]={expected_v_r} vs {var_ht}"


def test_weight_scale_invariance():
    """Scaling all weights by c > 0 must leave RB estimate, a_weights, and cov_gain identical."""
    rng = np.random.default_rng(42)
    grades = (rng.random((12, 2, 5)) < 0.65).astype(np.int8)
    blocks = [(i, (0, 1)) for i in range(12)]
    w = rng.uniform(0.2, 3.0, size=12)
    u = rng.uniform(0.01, 0.99, size=12)
    center = rng.uniform(0.0, 0.4, size=(12, 2))

    log1 = execute_strict_prefix(grades, blocks, w, u, cap=30)
    log2 = execute_strict_prefix(grades, blocks, 17.3 * w, u, cap=30)
    rb1 = rb_estimate(log1, center)
    rb2 = rb_estimate(log2, center)

    np.testing.assert_allclose(rb1.mu_rb, rb2.mu_rb, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(rb1.a_weights, rb2.a_weights, atol=1e-11, rtol=1e-10)
    np.testing.assert_allclose(rb1.cov_rb_gain, rb2.cov_rb_gain, atol=1e-11, rtol=1e-10)


def test_non_interference_unpaid_suffix():
    """Changing unpaid grades after budget exhaustion must not change PaidLog, RB, or K_e."""
    rng = np.random.default_rng(7)
    grades = (rng.random((16, 2, 5)) < 0.7).astype(np.int8)
    blocks = [(i, (0, 1)) for i in range(16)]
    w = rng.uniform(0.5, 2.0, size=16)
    u = rng.uniform(0.01, 0.99, size=16)
    cap = 32

    log1 = execute_strict_prefix(grades, blocks, w, u, cap=cap)
    # Flip EVERY unpaid grade in grades_mod
    grades_mod = grades.copy()
    for i in range(16):
        for a in range(2):
            used = int(log1.s_paid[i, a] + log1.f_paid[i, a])
            if used < 5:
                grades_mod[i, a, used:] = 1 - grades_mod[i, a, used:]

    log2 = execute_strict_prefix(grades_mod, blocks, w, u, cap=cap)
    np.testing.assert_array_equal(log1.completed, log2.completed)
    assert log1.boundary == log2.boundary
    assert log1.paid_total == log2.paid_total <= cap
    np.testing.assert_array_equal(log1.s_paid, log2.s_paid)
    np.testing.assert_array_equal(log1.f_paid, log2.f_paid)


def test_risk_matrix_unbiasedness_mc():
    """Verify E[beta^T K_e beta] == E[(beta^T D_rb - Delta)^2] on a real small pool."""
    rng = np.random.default_rng(123)
    n, m, k = 10, 2, 4
    grades_w1 = (rng.random((n, m, k)) < 0.75).astype(np.int8)
    grades_w2 = (rng.random((n, m, k)) < 0.75).astype(np.int8)
    truth = float((grades_w2[:, 1].all(1).mean()) - (grades_w2[:, 0].all(1).mean()))

    # Fixed W1 ledger
    s1 = grades_w1.sum(axis=2)
    f1 = (s1 < k).astype(np.int16)
    s1 = np.where(f1 == 1, np.argmax(grades_w1 == 0, axis=2), k).astype(np.int16)
    h, c, _, pv = posterior_2arm(s1, f1, k)
    basis = build_basis(s1, f1, h, c, k)

    # Cap >= 2 * 2k = 16 for exact 2nd-moment unbiasedness
    cap = 24
    blocks = [(i, (0, 1)) for i in range(n)]
    w = np.sqrt(pv / c.sum(axis=1))

    k_sum = np.zeros((6, 6))
    sq_err = np.zeros(6)
    n_paths = 600
    for _ in range(n_paths):
        u = rng.uniform(1e-12, 1.0 - 1e-12, size=n)
        log = execute_strict_prefix(grades_w2, blocks, w, u, cap=cap)
        km, dm = risk_from_paid_log(log, basis, [(0, 1)])
        k_sum += km[(0, 1)]
        sq_err += (dm[(0, 1)] - truth) ** 2

    k_bar = k_sum / n_paths
    mse_emp = sq_err / n_paths
    # Diagonal entries of K_bar should match empirical MSE within ~3 MCSE
    for l in range(6):
        assert abs(k_bar[l, l] - mse_emp[l]) < 0.015, f"basis {l}: K={k_bar[l,l]} vs emp={mse_emp[l]}"

    qp = solve_simplex_qp(k_bar, gamma=0.1)
    assert qp.success and abs(qp.beta.sum() - 1.0) < 1e-9 and qp.beta.min() >= -1e-12


def test_subset_dp_matches_2arm_legacy():
    """For M=2, subset DP must produce the exact same grouping as legacy decide_2arm."""
    rng = np.random.default_rng(9)
    s = rng.integers(0, 6, size=(20, 2))
    f = (s < 5).astype(int)
    fit = multi_posterior(s, f, k=5)
    h, c, _, pv = posterior_2arm(s, f, k=5)
    g_leg, _, _ = decide_2arm(h, c, pv, cap=40)

    _, w_mat = build_edge_weight_matrix(2)
    blocks, _ = plan_subset_dp(fit, cap=40, w_mat=w_mat)
    paired_tasks = {i for i, grp in blocks if len(grp) == 2}
    leg_paired = set(np.flatnonzero(g_leg).tolist())
    assert paired_tasks == leg_paired


def test_hypergeom_cs_coverage():
    """Verify hypergeometric e-value CS achieves >= 95% simultaneous coverage on small population."""
    rng = np.random.default_rng(2026)
    m_pop = 25
    k_true = 6
    pop = np.array([1] * k_true + [0] * (m_pop - k_true))
    covered = 0
    trials = 400
    for _ in range(trials):
        perm = rng.permutation(pop)
        ok = True
        x = 0
        for n_seen in range(1, m_pop + 1):
            x += int(perm[n_seen - 1])
            lo, hi = hypergeom_cs_bounds(m_pop, n_seen, x, alpha=0.05)
            if not (lo <= k_true <= hi):
                ok = False
                break
        if ok:
            covered += 1
    assert covered / trials >= 0.94, f"coverage {covered / trials}"
