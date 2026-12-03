"""Step 2 (RQ1): how good are the surrogates, and how wrong is their CEP on its own?

To avoid leakage, each model and its 5-fold CV tuning only use the 1,000-run
training pool. Accuracy, the E2 bias and rho are measured on the reference pool,
which the models never see. The surrogate-only CEP uses the 100,000 extra inputs.
Predictions are saved in results/preds/ because steps 3 and 5 need them.
"""
import json
import time
from multiprocessing import Pool

import numpy as np
import pandas as pd

from cepsur import config as C
from cepsur import tracking as T
from cepsur.data import load_pool, sha256, surrogate_inputs
from cepsur.features import BASE_FEATURES, GROUPS, base_features
from cepsur.sim3dof import NAMES
from cepsur.surrogates import MODELS, chosen_hyperparameters, make_model

PRED_DIR = C.RESULTS / "preds"


def r2(y, p):
    return 1 - np.sum((y - p) ** 2) / np.sum((y - y.mean()) ** 2)


def perm_importance(model, F, Y, rng, repeats=5):
    """How much the error grows when one input (group) is shuffled.

    Returned as MSE_shuffled / MSE - 1, averaged over a few shuffles.
    """
    base = np.mean(np.sum((model.predict(F) - Y) ** 2, 1))
    out = {}
    for g, cols in GROUPS.items():
        idx = [BASE_FEATURES.index(c) for c in cols]
        vals = []
        for _ in range(repeats):
            Fp = F.copy()
            perm = rng.permutation(len(F))
            Fp[:, idx] = F[perm][:, idx]
            vals.append(np.mean(np.sum((model.predict(Fp) - Y) ** 2, 1)) / base - 1)
        out[g] = (float(np.mean(vals)), float(np.std(vals, ddof=1)))
    return out


def work(s):
    seed = C.BASE_SEED + int(10 * s)
    tr, es, rf = (load_pool(s, p) for p in ("train", "est", "ref"))
    F_tr, F_es, F_rf = (base_features(d[NAMES].to_numpy()) for d in (tr, es, rf))
    Y_tr, Y_rf = tr[["x", "y"]].to_numpy(), rf[["x", "y"]].to_numpy()
    F_su = base_features(surrogate_inputs(s))
    R_rf = rf["R"].to_numpy()
    cep_ref = float(np.median(R_rf))
    out = []
    for name in MODELS:
        t0 = time.perf_counter()
        model = make_model(name, seed).fit(F_tr, Y_tr)
        fit_s = time.perf_counter() - t0
        P_rf, P_es, P_su = model.predict(F_rf), model.predict(F_es), model.predict(F_su)
        Rt_rf, Rt_su = np.hypot(*P_rf.T), np.hypot(*P_su.T)
        cep_sur = float(np.median(Rt_su))
        # confidence interval for the bias: both medians have sampling error,
        # so the reference runs and the surrogate inputs are resampled separately
        rng = np.random.default_rng(seed + 7)
        bs = np.empty(1000)
        for b in range(1000):
            cr = np.median(R_rf[rng.integers(0, R_rf.size, R_rf.size)])
            cs = np.median(Rt_su[rng.integers(0, Rt_su.size, Rt_su.size)])
            bs[b] = (cs - cr) / cr
        lo, hi = np.quantile(bs, [0.025, 0.975])
        ind, ind_t = (R_rf <= cep_ref).astype(float), (Rt_rf <= cep_ref).astype(float)
        rho = float(np.corrcoef(ind, ind_t)[0, 1])
        pi = perm_importance(model, F_rf[:5000], Y_rf[:5000], np.random.default_rng(seed + 11))
        PRED_DIR.mkdir(parents=True, exist_ok=True)
        ppath = PRED_DIR / f"{C.scale_tag(s)}_{name}.parquet"
        pd.DataFrame({"pool": ["est"] * len(P_es) + ["ref"] * len(P_rf) + ["surr"] * len(P_su),
                      "xhat": np.concatenate([P_es[:, 0], P_rf[:, 0], P_su[:, 0]]),
                      "yhat": np.concatenate([P_es[:, 1], P_rf[:, 1], P_su[:, 1]])}
                     ).to_parquet(ppath, index=False)
        out.append(dict(scale=s, model=name, seed=seed, fit_seconds=fit_s,
                        rmse_ref=float(np.sqrt(np.mean(np.sum((P_rf - Y_rf) ** 2, 1)))),
                        r2_x=float(r2(Y_rf[:, 0], P_rf[:, 0])), r2_y=float(r2(Y_rf[:, 1], P_rf[:, 1])),
                        cep_ref=cep_ref, cep_surr=cep_sur,
                        e2_bias_pct=100 * (cep_sur - cep_ref) / cep_ref,
                        e2_ci_lo_pct=100 * lo, e2_ci_hi_pct=100 * hi, rho=rho,
                        hyper=chosen_hyperparameters(model), perm=pi,
                        pred_file=str(ppath.relative_to(C.ROOT)), pred_sha256=sha256(ppath)))
        print(f"  s={s:g} {name:8s} fit {fit_s:5.1f}s  RMSE {out[-1]['rmse_ref']:7.1f}  "
              f"E2 bias {out[-1]['e2_bias_pct']:+5.2f}%  rho {rho:.3f}", flush=True)
    return out


if __name__ == "__main__":
    with Pool(2) as p:
        results = [r for chunk in p.map(work, [4.0, 2.0, 1.0, 0.5], chunksize=1) for r in chunk]
    rows, prow = [], []
    for r in sorted(results, key=lambda r: (r["scale"], MODELS.index(r["model"]))):
        with T.run("02_rq1_surrogates", f"{C.scale_tag(r['scale'])}_{r['model']}",
                   {"scale": r["scale"], "model": r["model"], "seed": r["seed"],
                    "features": "base(13)", "tuning": "5-fold CV on training pool",
                    **{f"hp_{k}": v for k, v in r["hyper"].items()}}) as run:
            T.log_metrics({k: r[k] for k in ("rmse_ref", "r2_x", "r2_y", "cep_ref", "cep_surr",
                                             "e2_bias_pct", "e2_ci_lo_pct", "e2_ci_hi_pct", "rho",
                                             "fit_seconds")})
            import mlflow
            mlflow.set_tag("pred_file", r["pred_file"])
            mlflow.set_tag("pred_sha256", r["pred_sha256"])
            rid = run.info.run_id
        rows.append({**{k: v for k, v in r.items() if k not in ("perm", "hyper")},
                     "r2_mean": (r["r2_x"] + r["r2_y"]) / 2, "hyper": json.dumps(r["hyper"]),
                     "mlflow_run_id": rid})
        for g, (m, sd) in r["perm"].items():
            prow.append(dict(scale=r["scale"], model=r["model"], group=g, rel_mse_increase=m,
                             sd=sd, mlflow_run_id=rid))
    pd.DataFrame(rows).to_csv(C.RESULTS / "rq1_surrogates.csv", index=False)
    pd.DataFrame(prow).to_csv(C.RESULTS / "rq1_permutation_importance.csv", index=False)
    print(pd.DataFrame(rows)[["scale", "model", "rmse_ref", "r2_mean", "cep_ref", "cep_surr",
                              "e2_bias_pct", "e2_ci_lo_pct", "e2_ci_hi_pct", "rho"]]
          .to_string(index=False, float_format=lambda v: f"{v:.3f}"))
