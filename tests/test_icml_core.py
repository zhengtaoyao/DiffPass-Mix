"""ICML 2027 exact analytical regression tests (§6.2, §9.4-A, §14.3)."""

from __future__ import annotations

import math
import numpy as np
import pytest

from diffpass_next.integrate import rb_moments
from diffpass_next.next_opt.gates import assess_goals
from diffpass_next.next_opt.selection import sysrs_native_schedule


def test_four_block_analytical_fixture_sec62():
    """Exact 4-block fixture from Section 6.2 (tol < 1e-9):
    2 completed blocks w=(1,1), boundary q w=3, 1 other remaining w=1, C=2, k=1, interval (0, 1/3).
      Single q:    g(t) = 3 t^2 (1-t) -> Z = 1/36, E[1/t] = 14/3, E[1/t^2] = 30
      RB-merge D=R: g(t) = t^2 (4-6t) -> Z = 5/162, E[1/t] = 24/5, E[1/t^2] = 162/5
    """
    w = np.array([1.0, 1.0, 3.0, 1.0], dtype=np.float64)
    comp = np.array([0, 1], dtype=np.int32)
    q = 2

    # Note: rb_moments scales weights by max(w) = 3.0, so w_s_scaled = 1/3 and F_j(t_s) = (1/3) * t_s = 1 * t_unscaled!
    # Therefore a_weights = E_g[1 / F_j(t)] = E_g[1 / (1 * t_unscaled)] = E_g[1 / t]!
    # And v_coeff = E_g[(1 - F_j) / F_j^2] = E_g[1 / t^2] - E_g[1 / t]!
    _, _, a_s, vc_s, log_z_s = rb_moments(w, comp, q, merge_indices=None)
    z_s = math.exp(log_z_s)
    e_inv_t = float(a_s[0])
    e_inv_t2 = float(vc_s[0] + a_s[0])

    assert abs(z_s - 1.0 / 36.0) < 1e-10, f"Z single={z_s}"
    assert abs(e_inv_t - 14.0 / 3.0) < 1e-9, f"E[1/t] single={e_inv_t}"
    assert abs(e_inv_t2 - 30.0) < 1e-9, f"E[1/t^2] single={e_inv_t2}"

    # Merged D = R = {2, 3}
    _, _, a_m, vc_m, log_z_m = rb_moments(w, comp, q, merge_indices=np.array([2, 3], dtype=np.int32))
    z_m = math.exp(log_z_m)
    e_inv_t_m = float(a_m[0])
    e_inv_t2_m = float(vc_m[0] + a_m[0])

    assert abs(z_m - 5.0 / 162.0) < 1e-10, f"Z merge={z_m}"
    assert abs(e_inv_t_m - 24.0 / 5.0) < 1e-9, f"E[1/t] merge={e_inv_t_m}"
    assert abs(e_inv_t2_m - 162.0 / 5.0) < 1e-9, f"E[1/t^2] merge={e_inv_t2_m}"


def test_equal_weight_identity_sec62():
    """Equal weights w_j = 1 across J blocks with n completed must satisfy E_g[A_j] == J / n."""
    for j_tot, n_comp in [(10, 3), (30, 8), (100, 20), (500, 95)]:
        w = np.ones(j_tot, dtype=np.float64)
        comp = np.arange(n_comp, dtype=np.int32)
        _, _, a_w, _, _ = rb_moments(w, comp, boundary=n_comp)
        np.testing.assert_allclose(a_w, j_tot / float(n_comp), rtol=1e-10, atol=1e-10)


def test_sysrs_native_fixtures_sec94a():
    """Exact Section 9.4-A fixtures for official SySRs schedule."""
    q3 = sysrs_native_schedule(m=3, n_budget=30, n_queries=100)
    assert q3 == [7, 11]
    used3 = 3 * 7 + 2 * (11 - 7)
    assert used3 == 29

    q4 = sysrs_native_schedule(m=4, n_budget=80, n_queries=100)
    assert q4 == [12, 16, 24]
    used4 = 4 * 12 + 3 * (16 - 12) + 2 * (24 - 16)
    assert used4 == 76


def test_assess_goals_sec143():
    """Comprehensive unit tests for Section 14.3 assess_goals."""
    def _ok_row(ph, ctrl, new, p=0.001):
        imp = ctrl - new
        return {"verified": True, "policy_hash": ph, "control": ctrl, "new": new, "ci_low": imp * 0.5, "ci_high": imp * 1.5, "p_holm": p}

    all_rows = {("G1_F", "histjoint", "mse"): _ok_row("pairH", 100.0, 90.0)}
    for ctrl in ("uniform_shared", "sysrs_cost", "uniform_tuned", "sysrs_cost_tuned"):
        all_rows[("G2_F", ctrl, "regret")] = _ok_row("polH", 0.02, 0.01)
        all_rows[("G2_F", ctrl, "top1_error")] = _ok_row("polH", 0.10, 0.05)
    for ctrl in ("sysrs_native", "syus", "uniform_shared_unit", "uniform_unit_tuned", "sysrs_unit_tuned"):
        all_rows[("G2_U", ctrl, "regret")] = _ok_row("polH", 0.02, 0.01)
        all_rows[("G2_U", ctrl, "top1_error")] = _ok_row("polH", 0.10, 0.05)

    st, _ = assess_goals(all_rows, "polH", "pairH")
    assert st == {"G1_F": "pass", "G2_F": "pass", "G2_U": "pass", "G2": "pass"}

    # G1 only 4% improvement -> not_met
    r4 = dict(all_rows)
    r4[("G1_F", "histjoint", "mse")] = _ok_row("pairH", 100.0, 96.0)
    st4, _ = assess_goals(r4, "polH", "pairH")
    assert st4["G1_F"] == "not_met"

    # CI crossing 0 -> not_met
    rc0 = dict(all_rows)
    rc0[("G2_F", "sysrs_cost", "regret")] = {"verified": True, "policy_hash": "polH", "control": 0.02, "new": 0.01, "ci_low": -0.001, "ci_high": 0.021, "p_holm": 0.01}
    stc0, _ = assess_goals(rc0, "polH", "pairH")
    assert stc0["G2_F"] == "not_met" and stc0["G2"] == "not_met"

    # Missing G2_U -> pending
    ru = {k: v for k, v in all_rows.items() if k[0] != "G2_U"}
    stu, _ = assess_goals(ru, "polH", "pairH")
    assert stu["G2_F"] == "pass" and stu["G2_U"] == "pending" and stu["G2"] == "pending"

    # Mismatched policy_hash -> ValueError
    rm = dict(all_rows)
    rm[("G2_F", "uniform_shared", "regret")] = _ok_row("WRONG", 0.02, 0.01)
    with pytest.raises(ValueError):
        assess_goals(rm, "polH", "pairH")

    # Proportions > 1 -> ValueError
    rp = dict(all_rows)
    rp[("G2_F", "uniform_shared", "regret")] = _ok_row("polH", 2.0, 1.0)
    with pytest.raises(ValueError):
        assess_goals(rp, "polH", "pairH")
