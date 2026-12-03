"""3-DOF point-mass simulator for an unguided high-power rocket (no parachute).

Axes: x = east, y = north, z = up, in metres, launch pad at the origin.

Main assumptions:
- on the rail the rocket can only move along the rail;
- after the rail the thrust points along the air-relative velocity
  (weathercocking), tilted a little by the thrust misalignment;
- density comes from the ISA troposphere; the sea-level temperature is an
  uncertain input, the sea-level pressure is kept at 101325 Pa;
- the impact point is found by linear interpolation to z = 0.

All runs of a batch are stepped together (NumPy arrays), with semi-implicit Euler.
"""
from __future__ import annotations

import numpy as np

G = 9.80665          # gravity [m/s^2]
R_AIR = 287.05       # gas constant of air [J/(kg K)]
LAPSE = 0.0065       # temperature lapse rate [K/m]
P0 = 101325.0        # sea-level pressure [Pa]
ISA_EXP = G / (R_AIR * LAPSE) - 1.0   # = 4.256, exponent of the density formula

# Nominal values, chosen close to the RocketPy example rocket.
NOM = dict(m_dry=14.0, m_prop=2.96, I_tot=6026.0, t_burn=3.9, d=0.127, Cd=0.50,
           rail_len=5.2, elev=84.0, azim=90.0, W10=4.0, Wdir=0.0, alpha=0.14, T0=288.15)

# Standard deviations at s = 1. In the study every one of them is multiplied by s.
SIG0 = dict(I_scale=0.01, tb_scale=0.02, mis=0.10, m_dry=0.10, Cd_scale=0.05,
            elev=0.5, azim=1.0, W10=1.0, Wdir=10.0, alpha=0.02, T0=3.0)

NAMES = ["I_scale", "tb_scale", "mis", "mis_az", "m_dry", "Cd_scale",
         "elev", "azim", "W10", "Wdir", "alpha", "T0"]


def sample(n: int, s: float, rng: np.random.Generator) -> np.ndarray:
    """n random input vectors at scale s (column order = NAMES)."""
    X = np.empty((n, 12))
    X[:, 0] = 1 + s * SIG0["I_scale"] * rng.standard_normal(n)        # total impulse factor
    X[:, 1] = 1 + s * SIG0["tb_scale"] * rng.standard_normal(n)       # burn time factor
    X[:, 2] = np.abs(s * SIG0["mis"] * rng.standard_normal(n))        # thrust misalignment [deg], >= 0
    X[:, 3] = rng.uniform(0.0, 360.0, n)                              # its direction [deg], not scaled
    X[:, 4] = NOM["m_dry"] + s * SIG0["m_dry"] * rng.standard_normal(n)   # dry mass [kg]
    X[:, 5] = 1 + s * SIG0["Cd_scale"] * rng.standard_normal(n)       # drag coefficient factor
    X[:, 6] = NOM["elev"] + s * SIG0["elev"] * rng.standard_normal(n)     # rail elevation [deg]
    X[:, 7] = NOM["azim"] + s * SIG0["azim"] * rng.standard_normal(n)     # rail azimuth [deg]
    X[:, 8] = np.clip(NOM["W10"] + s * SIG0["W10"] * rng.standard_normal(n), 0.0, None)  # wind at 10 m [m/s], no negative speeds
    X[:, 9] = NOM["Wdir"] + s * SIG0["Wdir"] * rng.standard_normal(n)     # wind heading [deg]
    X[:, 10] = np.clip(NOM["alpha"] + s * SIG0["alpha"] * rng.standard_normal(n), 0.02, None)  # shear exponent
    X[:, 11] = NOM["T0"] + s * SIG0["T0"] * rng.standard_normal(n)        # sea-level temperature [K]
    return X


def nominal_inputs() -> np.ndarray:
    """Inputs with zero uncertainty (s = 0), i.e. the nominal flight."""
    return sample(1, 0.0, np.random.default_rng(0))


def isa_density(z: np.ndarray, T0: np.ndarray) -> np.ndarray:
    """Air density from the ISA troposphere model.

    With T0 = 288.15 K this gives 1.225 kg/m^3 at sea level (checked in tests).
    A warmer day (higher T0) gives thinner air, as it should.
    """
    T = T0 - LAPSE * np.maximum(z, 0.0)
    return P0 / (R_AIR * T0) * (T / T0) ** ISA_EXP


def simulate(X: np.ndarray, dt: float = 0.01, tmax: float = 200.0, *, t_fine: float = 1.0,
             fine_factor: int = 20,
             drag: bool = True, thrust: bool = True, wind: bool = True,
             r0: np.ndarray | None = None, v0: np.ndarray | None = None):
    """Fly all rows of X and return (impact[n, 2], apogee[n], flight_time[n]).

    The first t_fine seconds use a smaller step (dt / fine_factor). Right after the
    rail the rocket turns into the wind very quickly, and with the normal step the
    impact point moved by tens of metres when dt was halved. With the small step at
    the start this problem went away (see 00_verify_simulator.py).

    drag / thrust / wind / r0 / v0 are only used by the verification tests
    (vacuum flight, coasting from a given state). The study uses the defaults.
    """
    n = X.shape[0]
    I = NOM["I_tot"] * X[:, 0]
    tb = NOM["t_burn"] * X[:, 1]
    F = I / tb                                  # constant thrust during the burn (boxcar)
    mp0 = NOM["m_prop"]
    mdot = mp0 / tb
    A = np.pi * NOM["d"] ** 2 / 4
    Cd = NOM["Cd"] * X[:, 5]
    el = np.deg2rad(X[:, 6]); az = np.deg2rad(X[:, 7])
    u_rail = np.stack([np.cos(el) * np.sin(az), np.cos(el) * np.cos(az), np.sin(el)], 1)
    mis = np.deg2rad(X[:, 2]); maz = np.deg2rad(X[:, 3])
    W10 = X[:, 8] if wind else np.zeros(n)
    wd = np.deg2rad(X[:, 9]); al = X[:, 10]; T0 = X[:, 11]

    r = np.zeros((n, 3)) if r0 is None else np.array(r0, float).copy()
    v = np.zeros((n, 3)) if v0 is None else np.array(v0, float).copy()
    on_rail_allowed = thrust and r0 is None and v0 is None
    k = 0
    t = 0.0
    h_fine = dt / fine_factor
    n_fine = int(round(t_fine / h_fine))
    alive = np.ones(n, bool)
    impact = np.full((n, 2), np.nan)
    t_imp = np.full(n, np.nan)
    apo = r[:, 2].copy()
    zhat = np.array([0.0, 0.0, 1.0])

    while alive.any() and t < tmax:
        h = h_fine if k < n_fine else dt
        z = r[:, 2]
        rho = isa_density(z, T0) if drag else np.zeros(n)
        Wm = W10 * (np.maximum(z, 1.0) / 10.0) ** al
        Wv = np.stack([Wm * np.sin(wd), Wm * np.cos(wd), np.zeros(n)], 1)
        vrel = v - Wv
        sp = np.linalg.norm(vrel, axis=1) + 1e-9
        # if the burn ends in the middle of a step, only that part of the step gets thrust;
        # without this the total impulse depended on dt (found in the vacuum apogee test)
        f_burn = np.clip((tb - t) / h, 0.0, 1.0) if thrust else np.zeros(n)
        m = X[:, 4] + np.maximum(mp0 - mdot * t, 0.0) * (f_burn > 0)
        on_rail = (np.linalg.norm(r, axis=1) < NOM["rail_len"]) & on_rail_allowed
        # thrust direction: along the rail while on it, then along the air-relative
        # velocity; a1, a2 are two vectors normal to it, used to tilt it by the
        # misalignment angle in the direction maz
        e = np.where(on_rail[:, None], u_rail, vrel / sp[:, None])
        a1 = np.cross(e, zhat)
        a1 = a1 / (np.linalg.norm(a1, axis=1) + 1e-9)[:, None]
        a2 = np.cross(e, a1)
        tilt = np.cos(maz)[:, None] * a1 + np.sin(maz)[:, None] * a2
        ed = np.cos(mis)[:, None] * e + np.sin(mis)[:, None] * tilt
        Fth = (F * f_burn)[:, None] * ed
        Fd = -0.5 * rho[:, None] * Cd[:, None] * A * sp[:, None] * vrel
        acc = (Fth + Fd) / m[:, None]
        acc[:, 2] -= G
        # on the rail keep only the acceleration along the rail (and never backwards)
        a_par = np.einsum("ij,ij->i", acc, u_rail).clip(min=0.0)
        acc = np.where(on_rail[:, None], a_par[:, None] * u_rail, acc)

        r_prev = r
        v = np.where(alive[:, None], v + acc * h, v)
        r = np.where(alive[:, None], r + v * h, r)
        k += 1
        t = k * h_fine if k <= n_fine else t_fine + (k - n_fine) * dt
        apo = np.maximum(apo, np.where(alive, r[:, 2], -np.inf))
        hit = alive & (r[:, 2] < 0.0) & (t > 1.0)   # t > 1 s: ignore the pad itself
        if hit.any():
            z0 = r_prev[hit, 2]; z1 = r[hit, 2]
            frac = z0 / (z0 - z1)                       # where between the two steps z = 0
            impact[hit] = r_prev[hit, :2] + frac[:, None] * (r[hit, :2] - r_prev[hit, :2])
            t_imp[hit] = t - h + frac * h
            alive &= ~hit
    return impact, apo, t_imp


def nominal_impact(dt: float = 0.01) -> np.ndarray:
    """Impact point of the nominal flight. Miss distances are measured from here."""
    return simulate(nominal_inputs(), dt=dt)[0][0]
