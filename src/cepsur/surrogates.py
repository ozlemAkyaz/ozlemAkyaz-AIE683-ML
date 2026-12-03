"""The five surrogate models and their hyperparameter search.

Tuning is done inside fit() with cross-validation, so a model never sees
anything except the data given to fit() (the training pool).
"""
from __future__ import annotations

import numpy as np
from lightgbm import LGBMRegressor
from sklearn.compose import TransformedTargetRegressor
from sklearn.linear_model import LassoCV, LinearRegression, RidgeCV
from sklearn.model_selection import GridSearchCV, KFold
from sklearn.multioutput import MultiOutputRegressor
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

MODELS = ["OLS", "Ridge", "Lasso", "LightGBM", "MLP"]

# 3 x 2 x 2 x 2 = 24 settings for LightGBM, 5 x 2 = 10 for the MLP
LGBM_GRID = {"num_leaves": [4, 7, 15], "learning_rate": [0.05, 0.1],
             "n_estimators": [1000, 3000], "min_child_samples": [5, 15]}
MLP_GRID = {"regressor__mlpregressor__alpha": [1e-4, 1e-3, 1e-2, 1e-1, 1.0],
            "regressor__mlpregressor__learning_rate_init": [1e-3, 3e-3]}


def make_model(name: str, seed: int, folds: int = 5, small_grid: bool = False):
    """Unfitted model that predicts the impact point (x, y) from the features.

    small_grid=True is used in the repeated CV (02b), where the whole tuning is
    repeated 50 times and the full grid would take too long on a CPU.
    """
    cv = KFold(folds, shuffle=True, random_state=seed)
    if name == "OLS":
        return make_pipeline(StandardScaler(), LinearRegression())
    # Ridge, Lasso and LightGBM fit x and y separately, each with its own tuning
    if name == "Ridge":
        return MultiOutputRegressor(make_pipeline(StandardScaler(),
                                                  RidgeCV(alphas=np.logspace(-4, 4, 41), cv=cv)))
    if name == "Lasso":
        return MultiOutputRegressor(make_pipeline(StandardScaler(),
                                                  LassoCV(cv=cv, alphas=60, max_iter=50_000,
                                                          random_state=seed)))
    if name == "LightGBM":
        grid = LGBM_GRID if not small_grid else {"num_leaves": [4, 7, 15], "learning_rate": [0.05],
                                                 "n_estimators": [1000, 3000], "min_child_samples": [10]}
        # deterministic + one thread: same result on every run
        base = LGBMRegressor(random_state=seed, n_jobs=1, deterministic=True, force_row_wise=True,
                             subsample=1.0, colsample_bytree=1.0, verbose=-1)
        return MultiOutputRegressor(GridSearchCV(base, grid, cv=cv, scoring="neg_mean_squared_error",
                                                 n_jobs=1))
    if name == "MLP":
        grid = MLP_GRID if not small_grid else {"regressor__mlpregressor__alpha": [1e-2, 1e-1, 1.0],
                                                "regressor__mlpregressor__learning_rate_init": [3e-3]}
        # two hidden layers of 64 ReLU units; inputs and targets are standardized,
        # early stopping uses 10 % of the training data
        net = make_pipeline(StandardScaler(),
                            MLPRegressor(hidden_layer_sizes=(64, 64), activation="relu", solver="adam",
                                         early_stopping=True, validation_fraction=0.1,
                                         n_iter_no_change=25, max_iter=3000, random_state=seed))
        model = TransformedTargetRegressor(regressor=net, transformer=StandardScaler())
        return GridSearchCV(model, grid, cv=cv, scoring="neg_mean_squared_error", n_jobs=1)
    raise ValueError(name)


def chosen_hyperparameters(model) -> dict:
    """Which hyperparameters the search picked (saved in MLflow)."""
    out = {}
    if isinstance(model, MultiOutputRegressor):
        for j, est in enumerate(model.estimators_):
            tag = "xy"[j]
            if isinstance(est, GridSearchCV):
                for k, v in est.best_params_.items():
                    out[f"{tag}_{k}"] = v
            else:
                last = est[-1]
                if hasattr(last, "alpha_"):
                    out[f"{tag}_alpha"] = float(last.alpha_)
    elif isinstance(model, GridSearchCV):
        for k, v in model.best_params_.items():
            out[k.split("__")[-1]] = v
        out["n_iter"] = int(model.best_estimator_.regressor_[-1].n_iter_)
    return out
