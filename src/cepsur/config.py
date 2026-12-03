"""Settings shared by every script.

Everything that changes the numbers in the report lives here, so if a value is
changed, all scripts (00 -> 05) have to be run again.
"""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"
TRACKING_URI = f"sqlite:///{ROOT / 'mlflow.db'}"   # one local file, easy to share with the repo

BASE_SEED = 6832026            # course code + year, so it is easy to remember
DT = 0.01                      # main integration step [s]
SCALES = [0.5, 1.0, 2.0, 4.0]  # scales used while developing the method
HELDOUT = [3.0]                # kept closed until the decision rule is written
POOLS = {"train": 1_000, "est": 20_000, "ref": 20_000, "surr": 100_000}
SIMULATED_POOLS = ("train", "est", "ref")   # "surr" is only inputs, never simulated
POOL_CODE = {"train": 1, "est": 2, "ref": 3, "surr": 4}   # used inside the seed

N_REPS = 200                   # repetitions for every estimator / region setting
N_EST = [50, 100, 200, 500]    # how many simulator runs the CEP estimators get
N_CAL = [200, 500]             # calibration set sizes for the regions
ALPHAS = [0.10, 0.01]          # 90 % and 99 % regions
CV_FOLDS = 5                   # tuning folds (inside the training pool only)
REPEATS = 10                   # 10 x 5 repeated CV when comparing the models


def scale_tag(s: float) -> str:
    """0.5 -> 's0p5', 4.0 -> 's4' (used in file names)."""
    return f"s{s:g}".replace(".", "p")
