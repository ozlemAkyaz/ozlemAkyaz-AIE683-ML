"""CEP estimators (E1, Gaussian fit, E2, PPI, E3).

Names used below:
  R          miss distances from the simulator on the n paired runs
  Rt         the surrogate's miss distances for the same n inputs
  RtM_sorted the surrogate's miss distances for the M extra inputs, sorted
"""
from __future__ import annotations

import numpy as np
from scipy.stats import norm, qmc
from sklearn.isotonic import isotonic_regression

# Fixed quasi-random normal points (2^16) for the Gaussian-fit CEP. Using the same
# points every time keeps this baseline deterministic and smooth.
_Z = norm.ppf(qmc.Sobol(d=2, scramble=True, seed=12345).random_base2(16))


def cep_plain(R: np.ndarray) -> float:
    """E1, plain Monte Carlo: just the median of the simulated misses."""
    return float(np.median(R))


def cep_gauss(Y: np.ndarray) -> float:
    """Baseline: fit a 2-D normal to the impact points and take its median miss.

    Works well while the impact cloud is close to Gaussian, but it becomes biased
    when it is not (s = 4 in the results).
    """
    mu, S = Y.mean(0), np.cov(Y.T)
    L = np.linalg.cholesky(S + 1e-9 * np.eye(2))
    return float(np.median(np.linalg.norm(mu + _Z @ L.T, axis=1)))


def cep_surrogate_only(RtM_sorted: np.ndarray) -> float:
    """E2: use only the surrogate (no simulator runs at all)."""
    return float(np.median(RtM_sorted))


def make_grid(R: np.ndarray, RtM_sorted: np.ndarray, size: int = 4000) -> np.ndarray:
    """Grid of r values where the CDF is evaluated.

    Only the n runs and the surrogate values are used here. Using the reference
    pool for the range would leak information about the true answer.
    """
    top = 1.25 * max(R.max(), RtM_sorted[int(0.999 * (RtM_sorted.size - 1))])
    return np.linspace(0.0, top, size)


def _ecdf(sorted_vals: np.ndarray, grid: np.ndarray) -> np.ndarray:
    # share of values <= r, for every r on the grid
    return np.searchsorted(sorted_vals, grid, side="right") / sorted_vals.size


def _quantile_from_cdf(F: np.ndarray, grid: np.ndarray, isotonic: bool = True, q: float = 0.5) -> float:
    # the control-variate CDF is not always increasing or inside [0, 1];
    # isotonic regression makes it monotone before the median is read off
    if isotonic:
        F = isotonic_regression(F, increasing=True)
    F = np.clip(F, 0.0, 1.0)
    k = int(np.searchsorted(F, q, side="left"))
    return float(grid[min(k, grid.size - 1)])


def cdf_cv(R, Rt, RtM_sorted, grid, beta: str | float = "fit") -> np.ndarray:
    """Control-variate estimate of the miss-distance CDF (Hesterberg & Nelson, 1998):

        F(r) = F_n(r) - beta(r) * (Ft_n(r) - Ft_M(r))

    The bracket is the surrogate's error on the n runs compared with its value on
    the big pool, so it is zero on average and the estimate stays unbiased.
    beta = 1      -> PPI (prediction-powered inference)
    beta = "fit"  -> E3, beta(r) = Cov(I, It) / Var(It) from the n paired runs
    """
    Rs, Rts = np.sort(R), np.sort(Rt)
    F_n, Ft_n, Ft_M = _ecdf(Rs, grid), _ecdf(Rts, grid), _ecdf(RtM_sorted, grid)
    if beta == "fit":
        # R <= r and Rt <= r at the same time  <=>  max(R, Rt) <= r
        both = _ecdf(np.sort(np.maximum(R, Rt)), grid)
        cov = both - F_n * Ft_n
        var = Ft_n * (1.0 - Ft_n)
        b = np.where(var > 1e-12, cov / np.maximum(var, 1e-12), 0.0)   # no info -> beta = 0 (plain MC)
    else:
        b = float(beta)
    return F_n - b * (Ft_n - Ft_M)


def cep_ppi(R, Rt, RtM_sorted, grid, isotonic=True) -> float:
    """PPI baseline (beta = 1)."""
    return _quantile_from_cdf(cdf_cv(R, Rt, RtM_sorted, grid, beta=1.0), grid, isotonic)


def cep_cv(R, Rt, RtM_sorted, grid, isotonic=True) -> float:
    """E3, the proposed estimator: fitted beta(r) + isotonic correction."""
    return _quantile_from_cdf(cdf_cv(R, Rt, RtM_sorted, grid, beta="fit"), grid, isotonic)
