"""Strict-prefix paid reader, budget-capped execution, and original HT threshold estimator."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class PaidLog:
    blocks: list[tuple[int, tuple[int, ...]]]
    weights: np.ndarray         # (J,) positive weights
    keys_u: np.ndarray          # (J,) uniform keys in (0, 1)
    keys_t: np.ndarray          # (J,) T_j = U_j / w_j
    completed: np.ndarray       # (|S|,) integer block indices in S (sorted ascending)
    boundary: int | None        # index q of first incomplete block, or None if full census
    tau: float                  # T_q, or np.inf if full census
    s_paid: np.ndarray          # (N, M) paid consecutive successes
    f_paid: np.ndarray          # (N, M) paid failure indicators (0 or 1)
    paid_total: int             # total reads charged (<= cap)
    balance_before_q: int       # r = cap - sum_{j in S} d_j
    cap: int
    n_tasks: int
    n_arms: int
    k: int


def execute_strict_prefix(
    grades: np.ndarray,
    blocks: list[tuple[int, tuple[int, ...]]],
    weights: np.ndarray,
    u_keys: np.ndarray,
    cap: int,
) -> PaidLog:
    """Execute strict-prefix priority sampling with pay-before-read and first-failure stopping.

    Parameters
    ----------
    grades : np.ndarray, shape (N, M, k), values in {0, 1} (or bool)
    blocks : list of (task_id, tuple_of_arm_ids) partitioning all (N * M) task-arms
    weights : np.ndarray, shape (J,), strictly positive
    u_keys : np.ndarray, shape (J,), strictly in (0, 1)
    cap : int, hard read budget
    """
    n, m, k = grades.shape
    weights = np.asarray(weights, dtype=np.float64)
    u_keys = np.asarray(u_keys, dtype=np.float64)
    if len(blocks) != len(weights) or len(blocks) != len(u_keys):
        raise ValueError("blocks/weights/u_keys length mismatch")
    if np.any(weights <= 0) or not np.all(np.isfinite(weights)):
        raise ValueError("weights must be finite positive")
    if np.any(u_keys <= 0) or np.any(u_keys >= 1):
        raise ValueError("u_keys must lie strictly in (0, 1)")

    t_keys = u_keys / weights
    order = np.argsort(t_keys, kind="stable")

    s_paid = np.zeros((n, m), dtype=np.int16)
    f_paid = np.zeros((n, m), dtype=np.int16)
    paid = 0
    completed: list[int] = []
    boundary: int | None = None
    tau = np.inf
    balance_before_q = cap

    for idx_np in order:
        idx = int(idx_np)
        task_i, arm_tuple = blocks[idx]
        if paid >= cap:
            boundary = idx
            tau = float(t_keys[idx])
            balance_before_q = 0
            break

        bal_start = cap - paid
        block_complete = True
        for arm in arm_tuple:
            for trial in range(k):
                if paid >= cap:
                    block_complete = False
                    break
                val = int(grades[task_i, arm, trial])
                if val < 0:
                    raise ValueError(f"missing required grade at ({task_i}, {arm}, {trial})")
                paid += 1
                if val == 1:
                    s_paid[task_i, arm] += 1
                else:
                    f_paid[task_i, arm] += 1
                    break
            if not block_complete:
                break

        if block_complete:
            completed.append(idx)
        else:
            boundary = idx
            tau = float(t_keys[idx])
            balance_before_q = bal_start
            break

    return PaidLog(
        blocks=blocks,
        weights=weights,
        keys_u=u_keys,
        keys_t=t_keys,
        completed=np.sort(np.asarray(completed, dtype=np.int32)),
        boundary=boundary,
        tau=tau,
        s_paid=s_paid,
        f_paid=f_paid,
        paid_total=paid,
        balance_before_q=balance_before_q,
        cap=cap,
        n_tasks=n,
        n_arms=m,
        k=k,
    )


def execute_cold_start(
    grades: np.ndarray,
    rng: np.random.Generator,
    cap: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, int, int]:
    """Cold-start W1: uniform random task order, all M arms paired per task in random arm order.

    Returns (s_paid (N,M), f_paid (N,M), mu_hat (M,), paid_total, completed_tasks).
    """
    n, m, k = grades.shape
    task_order = rng.permutation(n)
    arm_order = rng.permutation(m)
    s_paid = np.zeros((n, m), dtype=np.int16)
    f_paid = np.zeros((n, m), dtype=np.int16)
    paid = 0
    done_tasks: list[int] = []

    for task_i in task_order:
        if paid >= cap:
            break
        ok_task = True
        for arm in arm_order:
            for trial in range(k):
                if paid >= cap:
                    ok_task = False
                    break
                val = int(grades[task_i, arm, trial])
                paid += 1
                if val == 1:
                    s_paid[task_i, arm] += 1
                else:
                    f_paid[task_i, arm] += 1
                    break
            if not ok_task:
                break
        if ok_task:
            done_tasks.append(int(task_i))
        else:
            break

    if len(done_tasks) == 0:
        mu_hat = np.full(m, np.nan, dtype=np.float64)
    else:
        y_done = (s_paid[done_tasks] == k).astype(np.float64)
        mu_hat = y_done.mean(axis=0)
    return s_paid, f_paid, mu_hat, paid, len(done_tasks)


def ht_estimate(log: PaidLog, center: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Original threshold HT estimator (mu_hat (M,), V_hat (M, M)) from PaidLog and center (N, M)."""
    n, m, k = log.n_tasks, log.n_arms, log.k
    mu = center.sum(axis=0).astype(np.float64)
    v_mat = np.zeros((m, m), dtype=np.float64)

    if log.boundary is None:
        # Full census: exact true mean from paid ledger
        y_all = (log.s_paid == k).astype(np.float64)
        return y_all.mean(axis=0), v_mat

    tau = log.tau
    for idx in log.completed:
        task_i, arm_tuple = log.blocks[idx]
        p_j = min(1.0, float(log.weights[idx]) * tau)
        r_j = np.zeros(m, dtype=np.float64)
        for arm in arm_tuple:
            y_ia = 1.0 if log.s_paid[task_i, arm] == k else 0.0
            r_j[arm] = y_ia - center[task_i, arm]
        mu += r_j / p_j
        if p_j < 1.0:
            v_mat += ((1.0 - p_j) / (p_j * p_j)) * np.outer(r_j, r_j)

    return mu / n, v_mat / (n * n)
