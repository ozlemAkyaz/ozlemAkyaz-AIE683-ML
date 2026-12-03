"""Sanity checks for the CEP estimators and the regions."""
import numpy as np

from cepsur.estimators import cep_cv, cep_gauss, cep_plain, cep_ppi, make_grid
from cepsur.regions import ConformalEllipse, GaussianEllipse


def test_gauss_cep_of_circular_normal_is_rayleigh_median():
    rng = np.random.default_rng(0)
    Y = rng.standard_normal((200_000, 2)) * 10.0
    # circular normal -> Rayleigh distribution, median = sigma * sqrt(2 ln 2)
    assert abs(cep_gauss(Y) - 10.0 * np.sqrt(2 * np.log(2))) < 0.1


def test_perfect_surrogate_makes_cv_and_ppi_equal_the_big_sample_median():
    rng = np.random.default_rng(1)
    R_all = np.abs(rng.standard_normal(100_000)) * 100
    R = R_all[:100]
    RtM = np.sort(R_all)
    grid = make_grid(R, RtM)
    step = grid[1] - grid[0]
    for est in (cep_ppi, cep_cv):
        assert abs(est(R, R.copy(), RtM, grid) - np.median(R_all)) <= step


def test_useless_surrogate_cv_falls_back_to_plain_mc():
    rng = np.random.default_rng(2)
    R = np.abs(rng.standard_normal(500)) * 100
    Rt = np.abs(rng.standard_normal(500)) * 100       # has nothing to do with R, so beta should go to ~0
    RtM = np.sort(np.abs(rng.standard_normal(100_000)) * 100)
    grid = make_grid(R, RtM, size=20_000)
    assert abs(cep_cv(R, Rt, RtM, grid) - cep_plain(R)) < 6.0


def test_conformal_ellipse_has_marginal_coverage():
    rng = np.random.default_rng(3)
    shape = rng.standard_normal((1000, 2)) @ np.array([[2.0, 0.3], [0.0, 1.0]])
    cover = []
    for _ in range(300):
        cal = rng.standard_normal((200, 2)) * np.array([3.0, 1.0])   # shape is wrong on purpose: coverage must still hold
        test = rng.standard_normal((2000, 2)) * np.array([3.0, 1.0])
        cover.append(ConformalEllipse(shape, cal, 0.1).contains(test).mean())
    assert np.mean(cover) >= 0.89


def test_gaussian_ellipse_is_right_for_gaussian_data():
    rng = np.random.default_rng(4)
    cal = rng.standard_normal((20_000, 2))
    test = rng.standard_normal((20_000, 2))
    assert abs(GaussianEllipse(cal, 0.01).contains(test).mean() - 0.99) < 0.003
