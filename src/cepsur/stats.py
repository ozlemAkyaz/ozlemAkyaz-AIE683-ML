"""Statistical tests and intervals used in the evaluation."""
from __future__ import annotations

import numpy as np
from scipy import stats


def corrected_resampled_t(diff: np.ndarray, n_train: int, n_test: int):
    """Corrected resampled t-test (Nadeau & Bengio, 2003).

    diff: per-fold error differences of two models from repeated k-fold CV.
    The folds overlap, so the normal t-test is too optimistic; the extra
    n_test / n_train term in the variance corrects for that.
    """
    d = np.asarray(diff, float)
    J = d.size
    var = d.var(ddof=1)
    if var == 0:
        return np.inf * np.sign(d.mean()), 0.0 if d.mean() != 0 else 1.0
    t = d.mean() / np.sqrt((1.0 / J + n_test / n_train) * var)
    p = 2 * stats.t.sf(abs(t), df=J - 1)
    return float(t), float(p)


def holm(pvals) -> np.ndarray:
    """Holm adjustment for several comparisons (step-down)."""
    p = np.asarray(pvals, float)
    order = np.argsort(p)
    m = p.size
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        # smallest p is multiplied by m, the next by m-1, ...; keep it monotone
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj


def clopper_pearson(k: int, n: int, level: float = 0.95):
    """Exact binomial interval for k successes out of n."""
    a = 1 - level
    lo = 0.0 if k == 0 else stats.beta.ppf(a / 2, k, n - k + 1)
    hi = 1.0 if k == n else stats.beta.ppf(1 - a / 2, k + 1, n - k)
    return float(lo), float(hi)


def bootstrap_ci(fn, *arrays, B: int = 2000, level: float = 0.95, seed: int = 0):
    """Percentile bootstrap interval of fn(*arrays).

    The same row indices are used for all arrays, so paired data stays paired.
    """
    rng = np.random.default_rng(seed)
    n = len(arrays[0])
    vals = np.empty(B)
    for b in range(B):
        idx = rng.integers(0, n, n)
        vals[b] = fn(*[a[idx] for a in arrays])
    a = (1 - level) / 2
    return float(np.quantile(vals, a)), float(np.quantile(vals, 1 - a))
