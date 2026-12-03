"""Small known-answer tests for the statistics helpers."""
import numpy as np

from cepsur.stats import clopper_pearson, corrected_resampled_t, holm


def test_holm_matches_hand_computation():
    np.testing.assert_allclose(holm([0.01, 0.04, 0.03]), [0.03, 0.06, 0.06])


def test_clopper_pearson_known_value():
    lo, hi = clopper_pearson(0, 10)
    assert lo == 0.0 and abs(hi - 0.3085) < 1e-3


def test_corrected_t_is_more_conservative_than_naive():
    rng = np.random.default_rng(0)
    d = rng.normal(0.1, 1.0, 50)
    t_corr, _ = corrected_resampled_t(d, 800, 200)
    t_naive = d.mean() / (d.std(ddof=1) / np.sqrt(d.size))
    assert abs(t_corr) < abs(t_naive)
