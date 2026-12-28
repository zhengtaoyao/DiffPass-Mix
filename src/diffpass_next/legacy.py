"""Exact legacy 12-point grid EM posterior, Mix/FlatCost/Mix-R grouping, and multi-arm extension."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

GRID = np.array(
    [0.002, 0.04, 0.14, 0.3, 0.5, 0.68, 0.8, 0.9, 0.95, 0.98, 0.995, 0.9998],
    dtype=np.float64,
)
LOG_Q = np.log(GRID)
LOG_1MQ = np.log1p(-GRID)


@dataclass(frozen=True)
class JointFit:
    h: np.ndarray        # (N, M) predicted pass^k probability
    c: np.ndarray        # (N, M) predicted first-failure read cost
    g: np.ndarray        # (N, M, M) predicted E[q_a^k q_b^k] for pairs (a, b)
    pairvar: np.ndarray  # (N, M, M) pairwise diff variance v_{ab} >= 0.001


def _marginal_em_1d(s: np.ndarray, f: np.ndarray, steps: int = 8) -> tuple[np.ndarray, np.ndarray]:
    """Single-arm penalized EM on GRID. s, f have shape (N,). Returns (like (N,G), prior (G,))."""
    z = s[:, None] * LOG_Q[None, :] + f[:, None] * LOG_1MQ[None, :]
    like = np.exp(z - z.max(axis=1, keepdims=True))
    prior = np.full(len(GRID), 1.0 / len(GRID), dtype=np.float64)
    active = ((s + f) > 0)[:, None]
    for _ in range(steps):
        raw = like * prior[None, :]
        denom = raw.sum(axis=1, keepdims=True)
        count = ((raw / denom) * active).sum(axis=0) + 0.5
        prior = count / count.sum()
    return like, prior


def posterior_2arm(s: np.ndarray, f: np.ndarray, k: int, floor: float = 0.001) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Exact replica of legacy rf_joint.posterior for a single path: s, f shape (N, 2).

    Returns (h (N,2), c (N,2), g (N,), diffvar (N,)).
    """
    s = np.asarray(s, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    n = len(s)
    qk = GRID ** k
    ck = (1.0 - qk) / (1.0 - GRID)
    features = np.stack((qk, ck), axis=1)  # (G, 2)

    a_like, a_prior = _marginal_em_1d(s[:, 0], f[:, 0], steps=8)
    b_like, b_prior = _marginal_em_1d(s[:, 1], f[:, 1], steps=8)

    marg = a_prior[:, None] * b_prior[None, :]
    pi = marg.copy()
    seen = ((s + f).sum(axis=1) > 0)[:, None].astype(np.float64)
    seen_total = float(seen.sum())
    for _ in range(12):
        norm = ((a_like @ pi) * b_like).sum(axis=1, keepdims=True)
        count = pi * (a_like.T @ (b_like * seen / norm))
        pi = (count + 12.0 * marg) / (seen_total + 12.0)

    x = (a_like @ pi) * b_like
    norm = x.sum(axis=1, keepdims=True)
    y = (b_like @ pi.T) * a_like
    post_a = (y / norm) @ features
    post_b = (x / norm) @ features
    h = np.stack((post_a[:, 0], post_b[:, 0]), axis=1)
    c = np.stack((post_a[:, 1], post_b[:, 1]), axis=1)
    both = (((a_like * qk[None, :]) @ pi) * (b_like * qk[None, :])).sum(axis=1) / norm[:, 0]
    diffvar = h[:, 0] + h[:, 1] - 2.0 * both - (h[:, 1] - h[:, 0]) ** 2
    diffvar = np.maximum(floor, diffvar)
    return h, c, both, diffvar


def multi_posterior(s: np.ndarray, f: np.ndarray, k: int, floor: float = 0.001) -> JointFit:
    """Multi-arm encoder (M >= 2): global consistent marginals + pairwise joint correlation.

    For M == 2, matches exact legacy posterior_2arm!
    For M > 2, computes consistent per-arm marginals (h_a, c_a) and pairwise g_{ab}
    projected into [max(0, h_a + h_b - 1), min(h_a, h_b)].
    """
    s = np.asarray(s, dtype=np.float64)
    f = np.asarray(f, dtype=np.float64)
    n, m = s.shape
    qk = GRID ** k
    ck = (1.0 - qk) / (1.0 - GRID)
    features = np.stack((qk, ck), axis=1)

    if m == 2:
        h, c, both, dv = posterior_2arm(s, f, k, floor=floor)
        g = np.zeros((n, 2, 2), dtype=np.float64)
        g[:, 0, 0] = h[:, 0]
        g[:, 1, 1] = h[:, 1]
        g[:, 0, 1] = g[:, 1, 0] = both
        pv = np.zeros((n, 2, 2), dtype=np.float64)
        pv[:, 0, 1] = pv[:, 1, 0] = dv
        return JointFit(h=h, c=c, g=g, pairvar=pv)

    likes = []
    priors = []
    h = np.empty((n, m), dtype=np.float64)
    c = np.empty((n, m), dtype=np.float64)
    for arm in range(m):
        lk, pr = _marginal_em_1d(s[:, arm], f[:, arm], steps=8)
        likes.append(lk)
        priors.append(pr)
        raw = lk * pr[None, :]
        post = raw / raw.sum(axis=1, keepdims=True)
        vals = post @ features
        h[:, arm] = vals[:, 0]
        c[:, arm] = vals[:, 1]

    g = np.zeros((n, m, m), dtype=np.float64)
    pv = np.zeros((n, m, m), dtype=np.float64)
    for a in range(m):
        g[:, a, a] = h[:, a]
    for a in range(m):
        for b in range(a + 1, m):
            a_like, a_prior = likes[a], priors[a]
            b_like, b_prior = likes[b], priors[b]
            marg = a_prior[:, None] * b_prior[None, :]
            pi = marg.copy()
            seen = (((s[:, a] + f[:, a] + s[:, b] + f[:, b]) > 0))[:, None].astype(np.float64)
            seen_total = float(seen.sum())
            for _ in range(12):
                norm = ((a_like @ pi) * b_like).sum(axis=1, keepdims=True)
                count = pi * (a_like.T @ (b_like * seen / norm))
                pi = (count + 12.0 * marg) / (seen_total + 12.0)
            norm = ((a_like @ pi) * b_like).sum(axis=1)
            both = (((a_like * qk[None, :]) @ pi) * (b_like * qk[None, :])).sum(axis=1) / norm
            lo_b = np.maximum(0.0, h[:, a] + h[:, b] - 1.0)
            hi_b = np.minimum(h[:, a], h[:, b])
            both = np.clip(both, lo_b, hi_b)
            g[:, a, b] = g[:, b, a] = both
            dv = np.maximum(floor, h[:, a] + h[:, b] - 2.0 * both - (h[:, b] - h[:, a]) ** 2)
            pv[:, a, b] = pv[:, b, a] = dv
    return JointFit(h=h, c=c, g=g, pairvar=pv)


def decide_2arm(
    h: np.ndarray,
    c: np.ndarray,
    pairvar: np.ndarray,
    cap: int,
    floor: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Exact replica of rf_mix.decide for one path: h, c shape (N,2), pairvar shape (N,).

    Returns (group (N,) bool, w_arm (N,2), w_pair (N,)).
    """
    var = np.maximum(floor, h * (1.0 - h))
    w = np.sqrt(var / c)
    lo = 0.0
    hi = 1.0 / float(w.min())
    for _ in range(24):
        scale = 0.5 * (lo + hi)
        if float((np.minimum(1.0, w * scale) * c).sum()) <= cap:
            lo = scale
        else:
            hi = scale
    price = 1.0 / (hi ** 2)

    def obj(v: np.ndarray, cost: np.ndarray) -> np.ndarray:
        p = np.minimum(1.0, np.sqrt(v / (price * cost)))
        return (1.0 / p - 1.0) * v + p * cost * price

    singles = obj(var, c).sum(axis=1)
    paired = obj(pairvar, c.sum(axis=1))
    group = paired < (singles - 1e-10)
    return group, w, np.sqrt(pairvar / c.sum(axis=1))


def blocks_from_2arm_design(
    group: np.ndarray,
    w_arm: np.ndarray,
    w_pair: np.ndarray,
) -> tuple[list[tuple[int, tuple[int, ...]]], np.ndarray]:
    """Convert 2-arm (group, w_arm, w_pair) into explicit block list & weight array."""
    blocks: list[tuple[int, tuple[int, ...]]] = []
    weights: list[float] = []
    for i, is_pair in enumerate(group):
        if is_pair:
            blocks.append((i, (0, 1)))
            weights.append(float(w_pair[i]))
        else:
            blocks.append((i, (0,)))
            weights.append(float(w_arm[i, 0]))
            blocks.append((i, (1,)))
            weights.append(float(w_arm[i, 1]))
    return blocks, np.asarray(weights, dtype=np.float64)


def mix_r_design_2arm(
    s: np.ndarray,
    f: np.ndarray,
    k: int,
    cap: int,
    floor: float = 0.001,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, bool]:
    """Exact legacy Mix-R design for one path. Returns (h, c, group, w_arm, w_pair, triggered)."""
    h, c, _, pv = posterior_2arm(s, f, k, floor=floor)
    triggered = bool((s == k).sum() <= 1)
    if not triggered:
        group, w, wp = decide_2arm(h, c, pv, cap, floor=floor)
        return h, c, group, w, wp, False
    avg = float(c.mean())
    c_flat = np.full_like(c, avg)
    group, w_f, wp_f = decide_2arm(h, c_flat, pv, cap, floor=floor)
    ratio = c / avg
    w_t = w_f * np.sqrt(ratio)
    wp_t = wp_f * np.sqrt(ratio.mean(axis=1))
    return h, c, group, w_t, wp_t, True
