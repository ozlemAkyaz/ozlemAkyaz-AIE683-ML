"""Step 2b (RQ1): are the differences between the models significant?

10 x 5 repeated CV inside the training pool. In every outer fold the whole
procedure is repeated, tuning included (inner 3-fold CV, smaller grid), so the
test fold never affects the chosen hyperparameters (nested CV).
Each model is compared with the best one using the corrected resampled t-test
(Nadeau & Bengio, 2003) and Holm's correction.

This is the slow step (~30 min on two cores). Results are saved per scale, so if
the run stops it continues from the scales that are not done yet.
"""
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd
from sklearn.model_selection import RepeatedKFold

from cepsur import config as C
from cepsur import tracking as T
from cepsur.data import load_pool
from cepsur.features import base_features
from cepsur.sim3dof import NAMES
from cepsur.stats import corrected_resampled_t, holm
from cepsur.surrogates import MODELS, make_model


def work(s):
    seed = C.BASE_SEED + int(10 * s)
    tr = load_pool(s, "train")
    F, Y = base_features(tr[NAMES].to_numpy()), tr[["x", "y"]].to_numpy()
    rkf = RepeatedKFold(n_splits=C.CV_FOLDS, n_repeats=C.REPEATS, random_state=seed)
    rows = []
    t0 = time.perf_counter()
    for j, (a, b) in enumerate(rkf.split(F)):
        for name in MODELS:
            m = make_model(name, seed + j, folds=3, small_grid=True).fit(F[a], Y[a])
            rmse = float(np.sqrt(np.mean(np.sum((m.predict(F[b]) - Y[b]) ** 2, 1))))
            rows.append(dict(scale=s, split=j, model=name, rmse=rmse, n_train=len(a), n_test=len(b)))
        if j % 10 == 9:
            print(f"  s={s:g}: {j + 1} outer folds done ({time.perf_counter() - t0:.0f}s)", flush=True)
    pd.DataFrame(rows).to_csv(fold_path(s), index=False)        # save now, in case the run is interrupted
    return rows


def fold_path(s):
    return C.RESULTS / f"rq1_cv_folds_{C.scale_tag(s)}.csv"


def done(s):
    p = fold_path(s)
    return p.exists() and len(pd.read_csv(p)) == C.CV_FOLDS * C.REPEATS * len(MODELS)


if __name__ == "__main__":
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument("--scales", type=float, nargs="*", default=[4.0, 2.0, 1.0, 0.5])
    ap.add_argument("--out", default="rq1_repeated_cv.csv")
    args = ap.parse_args()
    todo = [s for s in args.scales if not done(s)]
    if todo:
        with Pool(min(2, len(todo))) as p:
            p.map(work, todo, chunksize=1)
    folds = pd.concat([pd.read_csv(fold_path(s)) for s in args.scales], ignore_index=True)
    summary = []
    for s, g in folds.groupby("scale"):
        wide = g.pivot(index="split", columns="model", values="rmse")
        best = wide.mean().idxmin()
        n_tr, n_te = int(g.n_train.iloc[0]), int(g.n_test.iloc[0])
        tests = {m: corrected_resampled_t((wide[m] - wide[best]).to_numpy(), n_tr, n_te)
                 for m in MODELS if m != best}
        p_adj = dict(zip(tests, holm([v[1] for v in tests.values()])))
        with T.run("02b_rq1_repeated_cv", f"{C.scale_tag(s)}_repeated_cv",
                   {"scale": s, "outer": "10x5 repeated KFold", "inner": "3-fold, reduced grid",
                    "test": "corrected resampled t + Holm", "best_model": best}) as run:
            for m in MODELS:
                T.log_metrics({f"cv_rmse_mean_{m}": wide[m].mean(), f"cv_rmse_sd_{m}": wide[m].std()})
            path = fold_path(s)
            g.assign(mlflow_run_id=run.info.run_id).to_csv(path, index=False)   # every row traceable
            import mlflow
            mlflow.log_artifact(str(path))
            for m in MODELS:
                t, p = tests.get(m, (np.nan, np.nan))
                summary.append(dict(scale=s, model=m, cv_rmse_mean=wide[m].mean(),
                                    cv_rmse_sd=wide[m].std(), best_model=best,
                                    diff_vs_best=(wide[m] - wide[best]).mean(), t_vs_best=t,
                                    p_vs_best=p, p_holm=p_adj.get(m, np.nan),
                                    mlflow_run_id=run.info.run_id))
    out = pd.DataFrame(summary)
    out.to_csv(C.RESULTS / args.out, index=False)
    print(out.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
