"""Checks of the simulator against cases with a known answer."""
import numpy as np
import pytest

from cepsur.sim3dof import G, NOM, isa_density, nominal_inputs, sample, simulate


def test_isa_density_matches_standard_table():
    T0 = np.full(3, 288.15)
    rho = isa_density(np.array([0.0, 1000.0, 3000.0]), T0)
    np.testing.assert_allclose(rho, [1.2250, 1.1117, 0.9093], rtol=1e-3)   # ISA table values


def test_warmer_day_means_thinner_air():
    assert isa_density(np.zeros(1), np.array([298.15]))[0] < isa_density(np.zeros(1), np.array([288.15]))[0]


@pytest.mark.parametrize("theta_deg", [30.0, 60.0])
def test_vacuum_coast_matches_parabola(theta_deg):
    v0, th = 200.0, np.deg2rad(theta_deg)
    X = nominal_inputs()
    imp, apo, tof = simulate(X, dt=0.01, drag=False, thrust=False, wind=False,
                             r0=np.zeros((1, 3)), v0=np.array([[v0 * np.cos(th), 0.0, v0 * np.sin(th)]]))
    rng_exact = v0 ** 2 * np.sin(2 * th) / G
    assert abs(imp[0, 0] - rng_exact) / rng_exact < 2e-3
    assert abs(tof[0] - 2 * v0 * np.sin(th) / G) < 0.02
    assert abs(apo[0] - (v0 * np.sin(th)) ** 2 / (2 * G)) / apo[0] < 2e-3


def vertical_vacuum_apogee():
    # rocket equation with gravity, burn phase + free coast to the top
    m0 = NOM["m_dry"] + NOM["m_prop"]; mb = NOM["m_dry"]
    tb = NOM["t_burn"]; mdot = NOM["m_prop"] / tb; ve = NOM["I_tot"] / NOM["m_prop"]
    vb = ve * np.log(m0 / mb) - G * tb
    hb = ve * (tb - mb / mdot * np.log(m0 / mb)) - 0.5 * G * tb ** 2
    return hb + vb ** 2 / (2 * G)


def test_vacuum_vertical_powered_flight():
    X = nominal_inputs()
    X[0, 6] = 90.0          # vertical rail
    X[0, 2] = 0.0           # no misalignment
    _, apo, _ = simulate(X, dt=0.005, drag=False, wind=False)
    exact = vertical_vacuum_apogee()
    assert abs(apo[0] - exact) / exact < 2e-3


def test_time_step_halving_is_first_order():
    X = sample(200, 2.0, np.random.default_rng(1))
    imps = [simulate(X, dt=dt)[0] for dt in (0.02, 0.01, 0.005)]
    d1 = np.sqrt(np.mean(np.sum((imps[0] - imps[1]) ** 2, 1)))
    d2 = np.sqrt(np.mean(np.sum((imps[1] - imps[2]) ** 2, 1)))
    assert 1.5 < d1 / d2 < 2.6   # first-order scheme: the change should about halve


def test_zero_uncertainty_is_deterministic():
    X = sample(5, 0.0, np.random.default_rng(3))
    imp = simulate(X)[0]
    assert np.ptp(imp, axis=0).max() < 1e-9
