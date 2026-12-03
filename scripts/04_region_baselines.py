"""Step 4: keep-out regions, Gaussian ellipse (C1) vs conformal ellipse (C2).

Calibration sets of n impacts come from the estimation pool (200 repetitions).
C2 takes its shape from the training pool, which is already simulated anyway.
Coverage is checked on the reference pool.
The extra row "C1, n = 20,000" fits the Gaussian ellipse to the whole estimation
pool: with that many runs the sampling error is tiny, so whatever coverage is
missing there comes from the Gaussian assumption itself.
"""
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from cepsur import config as C
from cepsur import tracking as T
from cepsur.data import load_pool
from cepsur.regions import ConformalEllipse, GaussianEllipse
from cepsur.stats import clopper_pearson

if __name__ == "__main__":
    rows = []
    for s in C.SCALES:
        Ytr = load_pool(s, "train")[["x", "y"]].to_numpy()
        Yes = load_pool(s, "est")[["x", "y"]].to_numpy()
        Yrf = load_pool(s, "ref")[["x", "y"]].to_numpy()
        rng = np.random.default_rng([C.BASE_SEED, 4, int(10 * s)])
        with T.run("04_regions", f"{C.scale_tag(s)}_regions",
                   {"scale": s, "n_reps": C.N_REPS, "n_cal": C.N_CAL, "alphas": C.ALPHAS,
                    "C2_shape": "training pool (1,000 runs)"}) as run:
            for a in C.ALPHAS:
                big = GaussianEllipse(Yes, a)
                rows.append(dict(scale=s, alpha=a, n=Yes.shape[0], method="C1", coverage_mean=big.contains(Yrf).mean(),
                                 coverage_p5=np.nan, share_below=np.nan, share_lo=np.nan, share_hi=np.nan,
                                 area_km2=big.area / 1e6, area_ratio_vs_C1=np.nan, p_area=np.nan,
                                 mlflow_run_id=run.info.run_id))
                for n in C.N_CAL:
                    cov = {"C1": np.empty(C.N_REPS), "C2": np.empty(C.N_REPS)}
                    area = {"C1": np.empty(C.N_REPS), "C2": np.empty(C.N_REPS)}
                    for i in range(C.N_REPS):
                        cal = Yes[rng.choice(Yes.shape[0], n, replace=False)]
                        for name, reg in (("C1", GaussianEllipse(cal, a)), ("C2", ConformalEllipse(Ytr, cal, a))):
                            cov[name][i] = reg.contains(Yrf).mean()
                            area[name][i] = reg.area / 1e6
                    p_area = wilcoxon(area["C1"], area["C2"]).pvalue
                    for name in ("C1", "C2"):
                        k = int((cov[name] < 1 - a).sum())
                        lo, hi = clopper_pearson(k, C.N_REPS)
                        rows.append(dict(scale=s, alpha=a, n=n, method=name, coverage_mean=cov[name].mean(),
                                         coverage_p5=np.quantile(cov[name], 0.05), share_below=k / C.N_REPS,
                                         share_lo=lo, share_hi=hi, area_km2=area[name].mean(),
                                         area_ratio_vs_C1=np.mean(area[name] / area["C1"]),
                                         p_area=p_area if name == "C2" else np.nan,
                                         mlflow_run_id=run.info.run_id))
                        T.log_metrics({f"cov_{name}_a{a}_n{n}": cov[name].mean(),
                                       f"area_{name}_a{a}_n{n}": area[name].mean()})
        print(f"s={s:g} done (run {run.info.run_id})", flush=True)
    out = pd.DataFrame(rows)
    out.to_csv(C.RESULTS / "regions.csv", index=False)
    print(out.drop(columns="mlflow_run_id").to_string(index=False, float_format=lambda v: f"{v:.4g}"))
