"""Unified Multi-Model Selection for BOTH G2-F (First-Failure Cost) and G2-U (Native Unit Cost).

All tie-breaking is strictly randomized (arm-permutation equivariant).
"""

from __future__ import annotations

import math
import numpy as np


def _random_argmax(arr: np.ndarray, rng: np.random.Generator) -> int:
    mx = float(np.max(arr))
    ties = np.flatnonzero(np.abs(arr - mx) <= 1e-15)
    return int(ties[int(rng.integers(len(ties)))])


def _random_argmin(arr: np.ndarray, rng: np.random.Generator) -> int:
    mn = float(np.min(arr))
    ties = np.flatnonzero(np.abs(arr - mn) <= 1e-15)
    return int(ties[int(rng.integers(len(ties)))])


def sysrs_native_schedule(m: int, n_budget: int, n_queries: int) -> list[int]:
    if n_budget <= m:
        return [min(1, n_queries)] * (m - 1)
    h_m = 0.5 + sum(1.0 / i for i in range(2, m + 1))
    qs = []
    q_prev = 0
    used = 0
    for t in range(1, m):
        m_t = m + 1 - t
        q_raw = int(math.ceil((n_budget - m) / (h_m * m_t)))
        q_t = max(q_prev, min(n_queries, q_raw))
        max_add = max(0, (n_budget - used) // m_t)
        if q_t - q_prev > max_add:
            q_t = q_prev + max_add
        used += m_t * (q_t - q_prev)
        qs.append(q_t)
        q_prev = q_t
    return qs


def run_sysrs_native(
    scores_mn: np.ndarray,
    n_budget: int,
    rng: np.random.Generator,
    task_perm: np.ndarray | None = None,
) -> tuple[int, int, list[int]]:
    m, n_q = scores_mn.shape
    perm = rng.permutation(n_q) if task_perm is None else task_perm
    qs = sysrs_native_schedule(m, n_budget, n_q)

    alive = list(range(m))
    sums = np.zeros(m, dtype=np.float64)
    q_prev = 0
    used = 0
    for q_t in qs:
        delta = q_t - q_prev
        if delta > 0:
            batch_idx = perm[q_prev:q_t]
            sums[alive] += scores_mn[np.ix_(alive, batch_idx)].sum(axis=1)
            used += len(alive) * delta
            q_prev = q_t
        if len(alive) > 1:
            means = sums[alive] / max(1, q_prev)
            alive.pop(_random_argmin(means, rng))
    return alive[0], used, qs


def run_syus_native(
    scores_mn: np.ndarray,
    n_budget: int,
    rng: np.random.Generator,
    task_perm: np.ndarray | None = None,
) -> tuple[int, int]:
    m, n_q = scores_mn.shape
    perm = rng.permutation(n_q) if task_perm is None else task_perm
    q_cnt = min(n_q, n_budget // m)
    if q_cnt <= 0:
        return int(rng.integers(m)), 0
    means = scores_mn[:, perm[:q_cnt]].mean(axis=1)
    return _random_argmax(means, rng), m * q_cnt


def run_diffpass_select_native(
    scores_mn: np.ndarray,
    n_budget: int,
    rng: np.random.Generator,
    task_perm: np.ndarray | None = None,
    kappa: float = 2.5,
    nu: float = 5.0,
    min_pilot: int = 3,
    max_drop_frac: float = 0.8,
) -> tuple[int, int]:
    """DiffPass-BSR (G2-U native cold-start branch — strictly arm-permutation equivariant):
    Dynamic harmonic schedule + variance-shrunk paired-difference t-elimination + batch pruning.
    """
    m, n_q = scores_mn.shape
    perm = rng.permutation(n_q) if task_perm is None else task_perm
    if n_budget <= m:
        return int(rng.integers(m)), 0
    if n_budget >= m * n_q:
        return _random_argmax(scores_mn.mean(axis=1), rng), m * n_q

    p_mat = scores_mn[:, perm]
    alive = list(range(m))
    sums = np.zeros(m, dtype=np.float64)
    used = 0
    q_prev = 0

    while len(alive) > 1 and q_prev < n_q:
        m_cur = len(alive)
        rem_b = n_budget - used
        if rem_b <= 0:
            break
        h_cur = 0.5 + sum(1.0 / i for i in range(2, m_cur + 1))
        q_target = int(math.ceil(max(0, rem_b + m_cur * q_prev - m_cur) / (h_cur * m_cur)))
        if q_target < q_prev:
            q_target = q_prev

        delta = min(max(0, q_target - q_prev), n_q - q_prev, rem_b // m_cur)
        if delta > 0:
            sums[alive] += p_mat[alive, q_prev : q_prev + delta].sum(axis=1)
            used += m_cur * delta
            q_prev += delta

        means = sums[alive] / max(1, q_prev)
        lead_pos = _random_argmax(means, rng)
        if q_prev >= min_pilot:
            sub = p_mat[alive, :q_prev]
            diffs = sub[lead_pos : lead_pos + 1, :] - sub
            d_means = diffs.mean(axis=1)
            d_vars = diffs.var(axis=1, ddof=1)
            mask = np.ones(m_cur, dtype=bool)
            mask[lead_pos] = False
            s0 = float(np.median(d_vars[mask])) if mask.any() else 0.0
            v_tilde = ((q_prev - 1.0) * d_vars + nu * s0) / (q_prev - 1.0 + nu)
            t_scores = np.where(mask, d_means / np.sqrt(np.maximum(1e-10, v_tilde / q_prev)), -np.inf)

            worst_pos = _random_argmax(t_scores, rng)
            drop_set = {worst_pos}
            if kappa is not None and m_cur > 2:
                cands = [i for i in range(m_cur) if i != lead_pos and i != worst_pos and t_scores[i] > kappa]
                cands.sort(key=lambda i: t_scores[i], reverse=True)
                max_extra = max(0, int(math.floor(m_cur * max_drop_frac)) - 1)
                for idx in cands[:max_extra]:
                    drop_set.add(idx)
            for idx in sorted(drop_set, reverse=True):
                alive.pop(idx)
        else:
            alive.pop(_random_argmin(means, rng))

    if len(alive) >= 1 and q_prev < n_q:
        extra = min(n_q - q_prev, (n_budget - used) // len(alive))
        if extra > 0:
            sums[alive] += p_mat[alive, q_prev : q_prev + extra].sum(axis=1)
            used += len(alive) * extra
            q_prev += extra
    means = sums[alive] / max(1, q_prev)
    return alive[_random_argmax(means, rng)], used


def _read_group_ff(
    grades: np.ndarray,
    task_i: int,
    arms: list[int],
    paid: int,
    cap: int,
) -> tuple[bool, dict[int, float], int]:
    k = grades.shape[2]
    y_out: dict[int, float] = {}
    for arm in arms:
        sc = 0
        for tr in range(k):
            if paid >= cap:
                return False, y_out, paid
            val = int(grades[task_i, arm, tr])
            paid += 1
            if val == 1:
                sc += 1
            else:
                break
        y_out[arm] = 1.0 if sc == k else 0.0
    return True, y_out, paid


def run_sysrs_cost(
    grades: np.ndarray,
    cap: int,
    rng: np.random.Generator,
    task_perm: np.ndarray | None = None,
    delay_first: float = 1.0,
) -> tuple[int, int]:
    n, m, _ = grades.shape
    perm = rng.permutation(n) if task_perm is None else task_perm
    omegas = [delay_first] + [1.0 / (m + 1 - t + 1) for t in range(2, m)]
    tot_w = sum(omegas)
    b_thresh = [int(math.floor(cap * sum(omegas[: t + 1]) / tot_w)) for t in range(m - 1)]
    b_thresh[-1] = cap

    alive = list(range(m))
    y_sum = np.zeros(m, dtype=np.float64)
    n_done = 0
    paid = 0
    phase = 0
    ptr = 0

    while paid < cap and ptr < n and len(alive) > 1:
        task_i = int(perm[ptr])
        ptr += 1
        ok, y_row, paid = _read_group_ff(grades, task_i, alive, paid, cap)
        if not ok:
            break
        n_done += 1
        for a, yv in y_row.items():
            y_sum[a] += yv
        while phase < m - 1 and len(alive) > 1 and paid >= b_thresh[phase]:
            means = y_sum[alive] / max(1, n_done)
            alive.pop(_random_argmin(means, rng))
            phase += 1

    if len(alive) == 1:
        return alive[0], paid
    if n_done == 0:
        return int(alive[int(rng.integers(len(alive)))]), paid
    means = y_sum[alive] / n_done
    return alive[_random_argmax(means, rng)], paid


def run_uniform_shared_ff(
    grades: np.ndarray,
    cap: int,
    rng: np.random.Generator,
    task_perm: np.ndarray | None = None,
    h_center: np.ndarray | None = None,
    theta: float = 0.0,
) -> tuple[int, np.ndarray, int]:
    n, m, _ = grades.shape
    perm = rng.permutation(n) if task_perm is None else task_perm
    paid = 0
    done_tasks: list[int] = []
    y_rows: list[np.ndarray] = []
    arms_all = list(range(m))

    for i in perm:
        if paid >= cap:
            break
        ok, y_row, paid = _read_group_ff(grades, int(i), arms_all, paid, cap)
        if not ok:
            break
        done_tasks.append(int(i))
        y_rows.append(np.array([y_row[a] for a in arms_all], dtype=np.float64))

    if not done_tasks:
        mu_hat = np.zeros(m) if h_center is None else h_center.mean(axis=0)
    else:
        y_arr = np.asarray(y_rows)
        mu_bar = y_arr.mean(axis=0)
        if h_center is not None and theta > 0.0:
            mu_hat = mu_bar + theta * (h_center.mean(axis=0) - h_center[done_tasks].mean(axis=0))
        else:
            mu_hat = mu_bar
    return _random_argmax(mu_hat, rng), mu_hat, paid


def run_diffpass_select_ff(
    grades: np.ndarray,
    cap: int,
    rng: np.random.Generator,
    task_perm: np.ndarray | None = None,
    h_center: np.ndarray | None = None,
    theta: float = 0.0,
    kappa: float = 2.5,
    nu: float = 5.0,
    pilot_frac: float = 0.35,
) -> tuple[int, np.ndarray, int]:
    """DiffPass-BSR (G2-F variable first-failure cost branch — strictly arm-permutation equivariant):
    Harmonic SySRs-Cost phase thresholds + optional W1 history control variate +
    variance-shrunk paired-difference t-elimination & batch pruning.
    """
    n, m, _ = grades.shape
    perm = rng.permutation(n) if task_perm is None else task_perm
    omegas = [1.0] + [1.0 / (m + 1 - t + 1) for t in range(2, m)]
    tot_w = sum(omegas)
    b_thresh = [int(math.floor(cap * sum(omegas[: t + 1]) / tot_w)) for t in range(m - 1)]
    b_thresh[-1] = cap

    alive = list(range(m))
    obs_tasks: list[int] = []
    obs_vals: dict[int, list[float]] = {a: [] for a in range(m)}
    paid = 0
    phase = 0
    ptr = 0

    def _corr_scores(al_list: list[int]) -> tuple[np.ndarray, np.ndarray | None]:
        t_c = len(obs_tasks)
        if t_c == 0:
            return np.zeros(len(al_list), dtype=np.float64), None
        y_mat = np.array([obs_vals[a][:t_c] for a in al_list], dtype=np.float64)
        if h_center is not None and theta > 0.0:
            h_sub = h_center[:, al_list]
            c_mat = y_mat - theta * h_sub[obs_tasks, :].T + theta * h_sub.mean(axis=0)[:, None]
        else:
            c_mat = y_mat
        return c_mat.mean(axis=1), c_mat

    while paid < cap and ptr < n and len(alive) > 1:
        task_i = int(perm[ptr])
        ptr += 1
        ok, y_row, paid = _read_group_ff(grades, task_i, alive, paid, cap)
        if not ok:
            break
        obs_tasks.append(task_i)
        for a in alive:
            obs_vals[a].append(y_row[a])

        while phase < m - 1 and len(alive) > 1 and paid >= b_thresh[phase]:
            means, c_mat = _corr_scores(alive)
            t_c = len(obs_tasks)
            if t_c >= 3 and c_mat is not None:
                lead_pos = _random_argmax(means, rng)
                diffs = c_mat[lead_pos : lead_pos + 1, :] - c_mat
                d_means = diffs.mean(axis=1)
                d_vars = diffs.var(axis=1, ddof=1)
                mask = np.ones(len(alive), dtype=bool)
                mask[lead_pos] = False
                s0 = float(np.median(d_vars[mask])) if mask.any() else 0.0
                v_tilde = ((t_c - 1.0) * d_vars + nu * s0) / (t_c - 1.0 + nu)
                t_scores = np.where(mask, d_means / np.sqrt(np.maximum(1e-10, v_tilde / t_c)), -np.inf)
                drop_pos = _random_argmax(t_scores, rng)
                drop_set = {drop_pos}
                if kappa is not None and len(alive) > 2:
                    cands = [i for i in range(len(alive)) if i != lead_pos and i != drop_pos and t_scores[i] > kappa]
                    cands.sort(key=lambda i: t_scores[i], reverse=True)
                    max_extra = max(0, (len(alive) // 2) - 1)
                    for idx in cands[:max_extra]:
                        drop_set.add(idx)
                for idx in sorted(drop_set, reverse=True):
                    alive.pop(idx)
                phase += len(drop_set)
            else:
                alive.pop(_random_argmin(means, rng))
                phase += 1

    mu_full = np.full(m, -1.0, dtype=np.float64)
    for a in range(m):
        if obs_vals[a]:
            mu_full[a] = float(np.mean(obs_vals[a]))
    means, _ = _corr_scores(alive)
    for idx, a in enumerate(alive):
        mu_full[a] = float(means[idx])

    return alive[_random_argmax(means, rng)], mu_full, paid
