"""Inputs -> features for the surrogate models.

Only a light encoding is done here. Physics-based features (e.g. wind
components) are left for the ablation study.
"""
import numpy as np

from .sim3dof import NAMES

BASE_FEATURES = ["I_scale", "tb_scale", "mis", "sin_mis_az", "cos_mis_az", "m_dry", "Cd_scale",
                 "elev", "azim", "W10", "Wdir", "alpha", "T0"]

# For permutation importance the sin and cos columns of the azimuth must be
# shuffled together, otherwise the importance of that input is split in two.
GROUPS = {name: [name] for name in NAMES if name != "mis_az"}
GROUPS["mis_az"] = ["sin_mis_az", "cos_mis_az"]


def base_features(X: np.ndarray) -> np.ndarray:
    # mis_az is an angle in [0, 360): 359 and 1 degrees are neighbours, so it is
    # given to the models as (sin, cos) instead of the raw value
    az = np.deg2rad(X[:, 3])
    cols = [X[:, 0], X[:, 1], X[:, 2], np.sin(az), np.cos(az)] + [X[:, j] for j in range(4, 12)]
    return np.column_stack(cols)
