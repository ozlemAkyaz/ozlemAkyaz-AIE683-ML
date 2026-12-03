"""Creating, saving and loading the simulation pools."""
from __future__ import annotations

import hashlib
import json
import os

import numpy as np
import pandas as pd

from . import config as C
from .sim3dof import NAMES, nominal_impact, sample, simulate


def pool_rng(s: float, pool: str) -> np.random.Generator:
    """Random generator for one (scale, pool) pair.

    The seed is built from the base seed, the scale and the pool code, so every
    pool gets its own stream and no two pools can share random numbers.
    """
    ss = np.random.SeedSequence([C.BASE_SEED, int(round(10 * s)), C.POOL_CODE[pool]])
    return np.random.default_rng(ss)


def pool_path(s: float, pool: str):
    # held-out scale goes to a separate folder so it is not opened by accident
    sub = "heldout" if s in C.HELDOUT else "pools"
    return C.DATA / sub / f"{C.scale_tag(s)}_{pool}.parquet"


def make_pool(s: float, pool: str, chunk: int = 5000) -> pd.DataFrame:
    """Sample the inputs of a pool and (if needed) run the simulator on them."""
    n = C.POOLS[pool]
    X = sample(n, s, pool_rng(s, pool))
    df = pd.DataFrame(X, columns=NAMES)
    if pool in C.SIMULATED_POOLS:
        y0 = nominal_impact(C.DT)          # aim point = impact of the nominal flight
        imp, apo, tof = [], [], []
        # simulate in chunks so memory stays small on Colab
        for i in range(0, n, chunk):
            a, b, c = simulate(X[i:i + chunk], dt=C.DT)
            imp.append(a); apo.append(b); tof.append(c)
        imp = np.vstack(imp) - y0
        df["x"] = imp[:, 0]
        df["y"] = imp[:, 1]
        df["R"] = np.hypot(imp[:, 0], imp[:, 1])   # miss distance
        df["apogee"] = np.concatenate(apo)
        df["tof"] = np.concatenate(tof)
        # every run must hit the ground before tmax, otherwise something is wrong
        assert np.isfinite(df[["x", "y"]].to_numpy()).all(), "a trajectory did not land"
    return df


def sha256(path) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def load_pool(s: float, pool: str) -> pd.DataFrame:
    """Read a pool after checking its hash against data/MANIFEST.json.

    s = 3 is refused on purpose. It can only be opened by setting
    CEPSUR_UNSEAL=1, which is planned once, for the final test.
    """
    if s in C.HELDOUT and os.environ.get("CEPSUR_UNSEAL") != "1":
        raise PermissionError(f"scale {s} is held out until the decision rule is fixed")
    path = pool_path(s, pool)
    manifest = json.loads((C.DATA / "MANIFEST.json").read_text())
    key = str(path.relative_to(C.DATA))
    if sha256(path) != manifest[key]["sha256"]:
        raise RuntimeError(f"{key} does not match its recorded hash")
    return pd.read_parquet(path)


def surrogate_inputs(s: float) -> np.ndarray:
    """The 100,000 inputs that only the surrogate sees.

    They are not saved to disk; the same seed gives the same array every time.
    """
    return sample(C.POOLS["surr"], s, pool_rng(s, "surr"))
