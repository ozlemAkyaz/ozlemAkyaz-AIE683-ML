"""Step 3: CEP estimators with n simulator runs (200 repetitions per setting).

Baselines: E1 (plain MC), Gaussian fit, E2 (surrogate only) and PPI (beta = 1).
E3 is also run, but only as a first check; its real study is RQ2 (week 11).
In each repetition all estimators get the same n runs from the estimation pool,
so the comparison is paired. The true CEP comes from the reference pool.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from cepsur import config as C
from cepsur import tracking as T
from cepsur.data import load_pool
from cepsur.estimators import cep_cv, cep_gauss, cep_plain, cep_ppi, cep_surrogate_only, make_grid
from cepsur.stats import holm
from cepsur.surrogates import MODELS

PRED = C.RESULTS / "preds"


def load_preds(s, model):
    d = pd.read_parquet(PRED / f"{C.scale_tag(s)}_{model}.parquet")
    es = d[d.pool == "est"][["xhat", "yhat"]].to_numpy()
    su = d[d.pool == "surr"][["xhat", "yhat"]].to_numpy()
    rf = d[d.pool == "ref"][["xhat", "yhat"]].to_numpy()
    return np.hypot(*es.T), np.sort(np.hypot(*su.T)), np.hypot(*rf.T)


def predicted_gains(R_rf, Rt_rf, cep):
    """Speed-ups that theory predicts from rho (E3: 1/(1-rho^2), PPI: Var(I)/Var(I-It)).

    Computed on the reference pool and only used for comparison (Fig. 3); the
    estimators themselves never use these numbers.
    """
    I, It = (R_rf <= cep).astype(float), (Rt_rf <= cep).astype(float)
    rho = np.corrcoef(I, It)[0, 1]
    return rho, 1 / (1 - rho ** 2), I.var() / (I - It).var()


if __name__ == "__main__":
    rows, reps_all = [], []
    for s in C.SCALES:
        es, rf = load_pool(s, "est"), load_pool(s, "ref")
        R_es, Y_es, R_rf = es.R.to_numpy(), es[["x", "y"]].to_numpy(), rf.R.to_numpy()
        cep_ref = float(np.median(R_rf))
        P = {m: load_preds(s, m) for m in MODELS}
        rng = np.random.default_rng([C.BASE_SEED, 3, int(10 * s)])
        est_names = ["E1", "Gauss"] + [f"{k}[{m}]" for m in MODELS for k in ("E2", "PPI", "E3")]
        with T.run("03_cep_estimators", f"{C.scale_tag(s)}_cep",
                   {"scale": s, "n_reps": C.N_REPS, "n_values": C.N_EST, "truth": "ref pool (20k)",
                    "grid": "4000 pts, from paired runs + surrogate pool"}) as run:
            for n in C.N_EST:
                vals = {k: np.empty(C.N_REPS) for k in est_names}
                for i in range(C.N_REPS):
                    idx = rng.choice(R_es.size, n, replace=False)
                    R = R_es[idx]
                    vals["E1"][i] = cep_plain(R)
                    vals["Gauss"][i] = cep_gauss(Y_es[idx])
                    for m in MODELS:
                        Rt_es, RtM, _ = P[m]
                        grid = make_grid(R, RtM)
                        vals[f"E2[{m}]"][i] = cep_surrogate_only(RtM)
                        vals[f"PPI[{m}]"][i] = cep_ppi(R, Rt_es[idx], RtM, grid)
                        vals[f"E3[{m}]"][i] = cep_cv(R, Rt_es[idx], RtM, grid)
                err = {k: v - cep_ref for k, v in vals.items()}
                se1 = err["E1"] ** 2
                pw = {k: wilcoxon(se1, err[k] ** 2).pvalue if k != "E1" and np.any(err[k] ** 2 != se1)
                      else np.nan for k in est_names}
                keys = [k for k in est_names if k != "E1"]
                padj = dict(zip(keys, holm([pw[k] for k in keys])))
                boot = np.random.default_rng([C.BASE_SEED, 33, int(10 * s), n])
                B = boot.integers(0, C.N_REPS, (2000, C.N_REPS))
                mse1_b = (se1[B]).mean(1)
                for k in est_names:
                    e = err[k]
                    rmse = float(np.sqrt(np.mean(e ** 2)))
                    sp_b = mse1_b / (e[B] ** 2).mean(1)
                    model = k[k.find("[") + 1:-1] if "[" in k else ""
                    rows.append(dict(scale=s, n=n, estimator=k.split("[")[0], surrogate=model,
                                     cep_ref=cep_ref, mean=float(vals[k].mean()),
                                     bias=float(e.mean()), bias_pct=100 * e.mean() / cep_ref,
                                     sd=float(vals[k].std(ddof=1)), rmse=rmse, rmse_pct=100 * rmse / cep_ref,
                                     speedup=float(np.mean(se1) / np.mean(e ** 2)) if np.mean(e ** 2) > 0 else np.inf,
                                     speedup_lo=float(np.quantile(sp_b, 0.025)),
                                     speedup_hi=float(np.quantile(sp_b, 0.975)),
                                     p_wilcoxon=pw[k], p_holm=padj.get(k, np.nan),
                                     mlflow_run_id=run.info.run_id))
                    reps_all.append(pd.DataFrame({"scale": s, "n": n, "estimator": k, "rep": np.arange(C.N_REPS),
                                                  "value": vals[k], "mlflow_run_id": run.info.run_id}))
                T.log_metrics({f"rmse_pct_{k.replace('[', '_').replace(']', '')}_n{n}":
                               100 * np.sqrt(np.mean(err[k] ** 2)) / cep_ref for k in est_names})
            for m in MODELS:
                rho, g_e3, g_ppi = predicted_gains(R_rf, P[m][2], cep_ref)
                T.log_metrics({f"rho_{m}": rho, f"pred_gain_E3_{m}": g_e3, f"pred_gain_PPI_{m}": g_ppi})
                rows.append(dict(scale=s, n=-1, estimator="predicted", surrogate=m, cep_ref=cep_ref,
                                 rho=rho, pred_gain_e3=g_e3, pred_gain_ppi=g_ppi,
                                 mlflow_run_id=run.info.run_id))
        print(f"s={s:g} done (run {run.info.run_id})", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "cep_estimators.csv", index=False)
    pd.concat(reps_all).to_parquet(C.RESULTS / "cep_estimator_reps.parquet", index=False)
    show = out[(out.n == 100) & (out.surrogate.isin(["", "LightGBM"]))]
    print(show[["scale", "estimator", "surrogate", "bias_pct", "sd", "rmse_pct", "speedup",
                "speedup_lo", "speedup_hi", "p_holm"]].to_string(index=False, float_format=lambda v: f"{v:.3g}"))
