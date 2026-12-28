"""Pillar 3: Multi-model shared-budget subset-DP planner & anytime-valid hypergeometric CI audit."""

from __future__ import annotations

from dataclasses import dataclass
from functools import lru_cache
import math
import numpy as np
from scipy.special import gammaln

from .legacy import JointFit
from .threshold import PaidLog


def build_edge_weight_matrix(
    m: int,
    edges: list[tuple[int, int]] | None = None,
    edge_weights: np.ndarray | None = None,
) -> tuple[list[tuple[int, int]], np.ndarray]:
    """Build W = sum_e eta_e u_e u_e^T for comparison edges."""
    if edges is None:
        edges = [(a, b) for a in range(m) for b in range(a + 1, m)]
    if edge_weights is None:
        eta = np.full(len(edges), 1.0 / len(edges), dtype=np.float64)
    else:
        eta = np.asarray(edge_weights, dtype=np.float64)
        eta = eta / eta.sum()

    w_mat = np.zeros((m, m), dtype=np.float64)
    for (a, b), w_e in zip(edges, eta):
        w_mat[a, a] += w_e
        w_mat[b, b] += w_e
        w_mat[a, b] -= w_e
        w_mat[b, a] -= w_e
    return edges, w_mat


def plan_correlated_blocks(
    fit: JointFit,
    w_mat: np.ndarray,
    alpha: float = 0.5,
    floor: float = 0.001,
) -> tuple[list[tuple[int, tuple[int, ...]]], np.ndarray]:
    """Correlated full-task blocking with tempered variance-to-cost priority weights.

    Keeps all M candidates on the same task together (preserving full same-task covariance
    cancellation across all M(M-1)/2 edges) and tempers weights w_i = (tr(W Sigma_i)/sum c_i)^{alpha/2}
    to prevent small-N inverse-probability variance explosion while retaining priority gains on large N.
    """
    n, m = fit.h.shape
    all_arms = tuple(range(m))
    blocks = [(i, all_arms) for i in range(n)]
    v_task = np.empty(n, dtype=np.float64)
    for i in range(n):
        sig = np.empty((m, m), dtype=np.float64)
        for a in range(m):
            sig[a, a] = fit.h[i, a] * (1.0 - fit.h[i, a])
            for b in range(a + 1, m):
                cov_ab = fit.g[i, a, b] - fit.h[i, a] * fit.h[i, b]
                sig[a, b] = sig[b, a] = cov_ab
        v_task[i] = max(floor, float(np.sum(w_mat * sig)))
    c_task = fit.c.sum(axis=1)
    w_base = np.sqrt(v_task / c_task)
    w_vec = np.power(w_base, alpha)
    return blocks, w_vec


def plan_subset_dp(
    fit: JointFit,
    cap: int,
    w_mat: np.ndarray,
    flat_cost: bool = False,
    floor: float = 0.001,
) -> tuple[list[tuple[int, tuple[int, ...]]], np.ndarray]:
    """Exact subset DP partitioning {0..M-1} into disjoint singletons and pairs per task.

    When M == 2 and W = [[1,-1],[-1,1]], recovers exact legacy Mix grouping!
    """
    n, m = fit.h.shape
    h = fit.h
    c = np.full_like(fit.c, float(fit.c.mean())) if flat_cost else fit.c

    # Single-arm variance proxies: v_{i,{a}} = max(floor, W_{aa} * h_a * (1 - h_a))
    var_single = np.maximum(floor, np.diag(w_mat)[None, :] * h * (1.0 - h))
    w_single = np.sqrt(var_single / c)

    # 24-step binary search for common price lambda using single-arm costs
    lo = 0.0
    hi = 1.0 / float(w_single.min())
    for _ in range(24):
        scale = 0.5 * (lo + hi)
        if float((np.minimum(1.0, w_single * scale) * c).sum()) <= cap:
            lo = scale
        else:
            hi = scale
    price = 1.0 / (hi ** 2)

    def obj_scalar(v: float, cost: float) -> float:
        p = min(1.0, math.sqrt(v / (price * cost)))
        return (1.0 / p - 1.0) * v + p * cost * price

    blocks: list[tuple[int, tuple[int, ...]]] = []
    weights: list[float] = []
    full_mask = (1 << m) - 1

    for i in range(n):
        j_single = [obj_scalar(float(var_single[i, a]), float(c[i, a])) for a in range(m)]
        j_pair: dict[tuple[int, int], tuple[float, float]] = {}
        for a in range(m):
            for b in range(a + 1, m):
                sig_aa = h[i, a] * (1.0 - h[i, a])
                sig_bb = h[i, b] * (1.0 - h[i, b])
                sig_ab = fit.g[i, a, b] - h[i, a] * h[i, b]
                tr_val = (
                    w_mat[a, a] * sig_aa
                    + w_mat[b, b] * sig_bb
                    + 2.0 * w_mat[a, b] * sig_ab
                )
                v_ab = max(floor, float(tr_val))
                c_ab = float(c[i, a] + c[i, b])
                j_pair[(a, b)] = (obj_scalar(v_ab, c_ab), math.sqrt(v_ab / c_ab))

        @lru_cache(maxsize=None)
        def dp(mask: int) -> tuple[float, tuple[tuple[int, ...], ...]]:
            if mask == 0:
                return 0.0, ()
            # Lowest set bit a
            lsb = mask & -mask
            a = lsb.bit_length() - 1
            rem = mask ^ lsb
            best_cost, best_part = dp(rem)
            best_cost += j_single[a]
            best_part = ((a,),) + best_part

            # Try pairing a with any b in rem (strictly better by 1e-10 to break ties toward singles)
            cur = rem
            while cur:
                b_bit = cur & -cur
                b = b_bit.bit_length() - 1
                cur ^= b_bit
                sub_cost, sub_part = dp(rem ^ b_bit)
                cand_cost = j_pair[(a, b)][0] + sub_cost
                if cand_cost < best_cost - 1e-10:
                    best_cost = cand_cost
                    best_part = ((a, b),) + sub_part
            return best_cost, best_part

        _, part = dp(full_mask)
        for grp in part:
            blocks.append((i, grp))
            if len(grp) == 1:
                weights.append(float(w_single[i, grp[0]]))
            else:
                weights.append(float(j_pair[grp][1]))

    return blocks, np.asarray(weights, dtype=np.float64)


# ---------------------------------------------------------------------------
# Anytime-valid hypergeometric confidence sequence (Section 7.3)
# ---------------------------------------------------------------------------

def _log_binom(n: int, k: int) -> float:
    if k < 0 or k > n:
        return -np.inf
    return float(gammaln(n + 1) - gammaln(k + 1) - gammaln(n - k + 1))


def hypergeom_cs_bounds(m_total: int, n_seen: int, x_pos: int, alpha: float) -> tuple[int, int]:
    """Exact anytime-valid [K_lo, K_hi] for total positives K in population M_total.

    Uses Beta(1,1) / hypergeometric e-value E_n(K) = [1/(n+1)] / P_K(x; n) < 1/alpha.
    """
    if n_seen == 0:
        return 0, m_total
    if n_seen == m_total:
        return x_pos, x_pos

    log_thresh = math.log(1.0 / alpha)
    log_denom_base = math.log(n_seen + 1)
    log_c_m_n = _log_binom(m_total, n_seen)

    k_min_feas = x_pos
    k_max_feas = m_total - (n_seen - x_pos)

    def accepted(k_val: int) -> bool:
        log_p = _log_binom(k_val, x_pos) + _log_binom(m_total - k_val, n_seen - x_pos) - log_c_m_n
        log_e = -log_denom_base - log_p
        return log_e < log_thresh

    # Mode of P_K(x; n) is near round(x_pos * (m_total + 1) / n_seen)
    k_mode = min(k_max_feas, max(k_min_feas, int(round(x_pos * m_total / n_seen))))
    if not accepted(k_mode):
        # Scan neighbors just in case of rounding
        for delta in (-1, 1, -2, 2):
            kc = k_mode + delta
            if k_min_feas <= kc <= k_max_feas and accepted(kc):
                k_mode = kc
                break

    # Binary search lower bound in [k_min_feas, k_mode]
    lo, hi = k_min_feas, k_mode
    while lo < hi:
        mid = (lo + hi) // 2
        if accepted(mid):
            hi = mid
        else:
            lo = mid + 1
    k_lo = lo

    # Binary search upper bound in [k_mode, k_max_feas]
    lo, hi = k_mode, k_max_feas
    while lo < hi:
        mid = (lo + hi + 1) // 2
        if accepted(mid):
            lo = mid
        else:
            hi = mid - 1
    k_hi = lo
    return k_lo, k_hi


@dataclass(frozen=True)
class AuditCI:
    lower: dict[tuple[int, int], float]
    upper: dict[tuple[int, int], float]
    certified_winner: int | None
    abstained: bool
    mean_width: float


def audit_confidence_intervals(
    log: PaidLog,
    edges: list[tuple[int, int]],
    mu_point: np.ndarray,
    alpha_fwer: float = 0.05,
    eps: float = 0.0,
) -> AuditCI:
    """Simultaneous anytime-valid CIs for all edges (a, b) with deterministic bound intersection.

    Returns AuditCI with certified winner (or abstained=True if no candidate beats all others).
    """
    n, m, k = log.n_tasks, log.n_arms, log.k
    in_s = np.zeros(len(log.blocks), dtype=bool)
    in_s[log.completed] = True

    if log.boundary is None:
        y_all = (log.s_paid == k).astype(np.float64).mean(axis=0)
        lo_map = {(a, b): float(y_all[b] - y_all[a]) for a, b in edges}
        hi_map = dict(lo_map)
        best_a = int(np.argmax(y_all))
        return AuditCI(lower=lo_map, upper=hi_map, certified_winner=best_a, abstained=False, mean_width=0.0)

    # Deterministic bounds from ALL resolved task-arms (including partial boundary reads!)
    det_pos = (log.s_paid == k).sum(axis=0)
    det_neg = (log.f_paid == 1).sum(axis=0)
    det_mu_lo = det_pos / float(n)
    det_mu_hi = 1.0 - det_neg / float(n)

    alpha_edge = alpha_fwer / max(1, len(edges))
    lo_map: dict[tuple[int, int], float] = {}
    hi_map: dict[tuple[int, int], float] = {}

    for a, b in edges:
        # Partition blocks containing a or b into up to 3 types x 2 weight strata
        buckets: dict[int, list[int]] = {0: [], 1: [], 2: []}
        for j, (task_i, arm_tuple) in enumerate(log.blocks):
            has_a = a in arm_tuple
            has_b = b in arm_tuple
            if has_a and has_b:
                buckets[2].append(j)
            elif has_a:
                buckets[0].append(j)
            elif has_b:
                buckets[1].append(j)

        strata: list[list[int]] = []
        for btype in (0, 1, 2):
            idxs = buckets[btype]
            if not idxs:
                continue
            if len(idxs) < 4:
                strata.append(idxs)
            else:
                ws = log.weights[idxs]
                med = float(np.median(ws))
                low_g = [j for j in idxs if log.weights[j] <= med]
                high_g = [j for j in idxs if log.weights[j] > med]
                if low_g and high_g:
                    strata.append(low_g)
                    strata.append(high_g)
                else:
                    strata.append(idxs)

        alpha_bin = alpha_edge / max(1, 2 * len(strata))
        sum_lo = 0.0
        sum_hi = 0.0
        for grp in strata:
            w_min = float(np.min(log.weights[grp]))
            # Audit key R_j = U_j / w_min >= T_j; R_j < tau guarantees j in S!
            seen_grp = [j for j in grp if (log.keys_u[j] / w_min) < log.tau]
            n_seen = len(seen_grp)
            x_pos = 0
            x_neg = 0
            for j in seen_grp:
                task_i, arm_tuple = log.blocks[j]
                z_j = 0
                if b in arm_tuple and log.s_paid[task_i, b] == k:
                    z_j += 1
                if a in arm_tuple and log.s_paid[task_i, a] == k:
                    z_j -= 1
                if z_j == 1:
                    x_pos += 1
                elif z_j == -1:
                    x_neg += 1
            pos_lo, pos_hi = hypergeom_cs_bounds(len(grp), n_seen, x_pos, alpha_bin)
            neg_lo, neg_hi = hypergeom_cs_bounds(len(grp), n_seen, x_neg, alpha_bin)
            sum_lo += (pos_lo - neg_hi)
            sum_hi += (pos_hi - neg_lo)

        ci_lo = max(-1.0, sum_lo / n, float(det_mu_lo[b] - det_mu_hi[a]))
        ci_hi = min(1.0, sum_hi / n, float(det_mu_hi[b] - det_mu_lo[a]))
        if ci_lo > ci_hi:
            # Empty intersection fallback to deterministic bounds
            ci_lo = float(det_mu_lo[b] - det_mu_hi[a])
            ci_hi = float(det_mu_hi[b] - det_mu_lo[a])
        lo_map[(a, b)] = ci_lo
        hi_map[(a, b)] = ci_hi

    # Check if any candidate a has max_{b != a} U(mu_b - mu_a) <= eps
    eligible: list[int] = []
    for a in range(m):
        max_u = -np.inf
        for b in range(m):
            if b == a:
                continue
            if (a, b) in hi_map:
                u_ba = hi_map[(a, b)]          # upper bound on mu_b - mu_a
            else:
                u_ba = -lo_map[(b, a)]         # upper bound on mu_b - mu_a = -(lower on mu_a - mu_b)
            max_u = max(max_u, u_ba)
        if max_u <= eps + 1e-12:
            eligible.append(a)

    if eligible:
        winner = max(eligible, key=lambda idx: float(mu_point[idx]))
        abstained = False
    else:
        winner = None
        abstained = True

    mean_width = float(np.mean([hi_map[e] - lo_map[e] for e in edges])) if edges else 0.0
    return AuditCI(
        lower=lo_map,
        upper=hi_map,
        certified_winner=winner,
        abstained=abstained,
        mean_width=mean_width,
    )
