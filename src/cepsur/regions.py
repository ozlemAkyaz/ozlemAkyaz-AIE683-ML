"""Keep-out regions for the impact points.

C1 = Gaussian ellipse (what is usually reported)
C2 = conformal ellipse (same shape idea, radius from split conformal prediction)
C3 (KDE-shaped conformal region) will be added in week 12.
"""
from __future__ import annotations

import math

import numpy as np
from scipy.stats import chi2


def _md2(Y, mu, Sinv):
    # squared Mahalanobis distance of every row of Y
    d = Y - mu
    return np.einsum("ij,jk,ik->i", d, Sinv, d)


class GaussianEllipse:
    """C1: mean and covariance from the n impacts, radius from the chi-square(2) quantile.

    This is exact only if the impacts are really Gaussian.
    """

    def __init__(self, Ycal: np.ndarray, alpha: float):
        self.mu, self.S = Ycal.mean(0), np.cov(Ycal.T)
        self.Sinv = np.linalg.inv(self.S)
        self.q = chi2.ppf(1 - alpha, 2)
        self.area = math.pi * self.q * math.sqrt(np.linalg.det(self.S))

    def contains(self, Y):
        return _md2(Y, self.mu, self.Sinv) <= self.q


class ConformalEllipse:
    """C2: split-conformal ellipse.

    The shape (mean, covariance) comes from the training pool, which is already
    simulated for the surrogate, so it is fixed before calibration. The radius is
    the k-th smallest score of the n calibration impacts, k = ceil((n+1)(1-alpha)).
    This gives coverage >= 1 - alpha on average without assuming a Gaussian.
    """

    def __init__(self, Yshape: np.ndarray, Ycal: np.ndarray, alpha: float):
        self.mu, self.S = Yshape.mean(0), np.cov(Yshape.T)
        self.Sinv = np.linalg.inv(self.S)
        n = len(Ycal)
        k = math.ceil((n + 1) * (1 - alpha))
        if k > n:   # e.g. alpha = 0.01 needs at least 99 calibration impacts
            raise ValueError(f"n = {n} is too small for alpha = {alpha}")
        self.q = np.sort(_md2(Ycal, self.mu, self.Sinv))[k - 1]
        self.area = math.pi * self.q * math.sqrt(np.linalg.det(self.S))

    def contains(self, Y):
        return _md2(Y, self.mu, self.Sinv) <= self.q
