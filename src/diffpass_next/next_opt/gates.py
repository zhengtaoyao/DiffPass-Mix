"""Automated ICML 2027 Goal Gate Assessment (Section 14.3)."""

from __future__ import annotations

from math import isfinite


def assess_goals(rows, policy_hash, pair_hash, extra=None, alpha=0.05):
    """Assess G1_F, G2_F, G2_U, and overall G2 strictly from verified paired statistics.

    All values must be raw Python proportions/MSE floats (not formatted strings).
    """
    controls = {
        "G1_F": {"histjoint"},
        "G2_F": {"uniform_shared", "sysrs_cost", "uniform_tuned", "sysrs_cost_tuned"},
        "G2_U": {
            "sysrs_native",
            "syus",
            "uniform_shared_unit",
            "uniform_unit_tuned",
            "sysrs_unit_tuned",
        },
    }
    for protocol, ids in (extra or {}).items():
        controls[protocol].update(ids)
    if not (policy_hash and pair_hash and 0 < alpha <= 0.05):
        raise ValueError("invalid lock")

    states, details = {}, {}
    for protocol, names in controls.items():
        metrics = ("mse",) if protocol == "G1_F" else ("regret", "top1_error")
        required_hash = pair_hash if protocol == "G1_F" else policy_hash
        cells = {}
        for name in sorted(names):
            for metric in metrics:
                key = (protocol, name, metric)
                row = rows.get(key)
                state = "pending"
                if row and row.get("verified") is True:
                    if row.get("policy_hash") != required_hash:
                        raise ValueError("different policy in a locked comparison")
                    vals = [row.get(k) for k in ("control", "new", "ci_low", "ci_high", "p_holm")]
                    if not all(type(x) in (int, float) and isfinite(x) for x in vals):
                        raise ValueError("invalid statistic")
                    ctrl, new, lo, hi, p = vals
                    if min(ctrl, new) < 0 or not 0 <= p <= 1 or lo > hi:
                        raise ValueError("inconsistent statistic")
                    if metric != "mse" and max(ctrl, new) > 1:
                        raise ValueError("use proportions")
                    improvement = ctrl - new
                    if not lo - 1e-12 <= improvement <= hi + 1e-12:
                        raise ValueError("recompute symmetric paired interval")
                    passed = improvement > 0 and lo > 0 and p < alpha
                    if protocol == "G1_F" and name == "histjoint":
                        passed = passed and ctrl > 0 and new <= 0.95 * ctrl
                    state = "pass" if passed else "not_met"
                cells["/".join(key)] = state
        values = set(cells.values())
        states[protocol] = (
            "not_met" if "not_met" in values else "pass" if values == {"pass"} else "pending"
        )
        details.update(cells)

    both = {states["G2_F"], states["G2_U"]}
    states["G2"] = (
        "not_met" if "not_met" in both else "pass" if both == {"pass"} else "pending"
    )
    return states, details
