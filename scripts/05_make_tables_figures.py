"""Step 5: make the tables, figures and numbers used in the report.

Everything is read from results/*.csv. Tables (LaTeX) and the numbers quoted in
the text (as LaTeX macros, numbers.tex) go to results/tables/, figures to
figures/. So no result is typed into the report by hand.
"""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cepsur import config as C  # noqa: E402
from cepsur.data import load_pool  # noqa: E402
from cepsur.regions import GaussianEllipse  # noqa: E402
from cepsur.sim3dof import NOM, SIG0  # noqa: E402

TABLES = C.RESULTS / "tables"
TABLES.mkdir(parents=True, exist_ok=True)
FIG = C.FIGURES
FIG.mkdir(exist_ok=True)
R = C.RESULTS

# colours checked for colour-blind readers; markers and line styles are added too,
# so the figures also work in black-and-white print
SLOT = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"]
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
plt.rcParams.update({
    "font.family": "serif", "font.serif": ["STIXGeneral", "DejaVu Serif"], "mathtext.fontset": "stix",
    "font.size": 8, "axes.labelsize": 8, "axes.titlesize": 8, "legend.fontsize": 7,
    "xtick.labelsize": 7, "ytick.labelsize": 7, "axes.edgecolor": INK2, "axes.labelcolor": INK,
    "xtick.color": INK2, "ytick.color": INK2, "axes.grid": True, "grid.color": GRID,
    "grid.linewidth": 0.6, "axes.axisbelow": True, "lines.linewidth": 1.6, "savefig.dpi": 300,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})

f1 = lambda v: f"{v:.1f}"  # noqa: E731
f2 = lambda v: f"{v:.2f}"  # noqa: E731
f3 = lambda v: f"{v:.3f}"  # noqa: E731
pct = lambda v, d=1: f"{v:.{d}f}\\%"  # noqa: E731
sgn = lambda v, d=1: (f"$+${v:.{d}f}" if v > 0 else f"$-${abs(v):.{d}f}") if round(v, d) != 0 else f"{0:.{d}f}"  # noqa: E731
SC = C.SCALES
macros = {}


def mac(name, value):
    macros[name] = value


def short(rid):
    return str(rid)[:8]


# ---------------------------------------------------------------- data, verification
manifest = json.loads((C.DATA / "MANIFEST.json").read_text())
mac("TotalRuns", f"{sum(m['rows'] for m in manifest.values()):,}".replace(",", "{,}"))
ver = pd.read_csv(R / "verification.csv")
get = lambda chk, case: ver[(ver.check == chk) & (ver.case == case)].iloc[0]  # noqa: E731
mac("VerCoastErr", f"{100 * max(abs(get('vacuum coast range', f'theta={t} deg, dt=0.01').rel_error) for t in (30, 60)):.2f}\\%")
mac("VerApoErr", f"{100 * abs(get('vacuum vertical apogee', 'dt=0.01').rel_error):.2f}\\%")
mac("VerApoErrHalf", f"{100 * abs(get('vacuum vertical apogee', 'dt=0.005').rel_error):.3f}\\%")
mac("VerIsaErr", f"{100 * ver[ver.check == 'ISA density'].rel_error.abs().max():.2f}\\%")
h = ver[ver.case.str.contains("dt=0.01 vs 0.005")]
mac("VerHalfRmsMin", f1(h[h.check.str.contains('RMS')].value.min()))
mac("VerHalfRmsMax", f1(h[h.check.str.contains('RMS')].value.max()))
mac("VerHalfCepMax", f"{100 * h[h.check.str.contains('CEP')].rel_error.abs().max():.2f}\\%")
import mlflow  # noqa: E402

mlflow.set_tracking_uri(C.TRACKING_URI)
gen = mlflow.search_runs(experiment_names=["01_data"]).iloc[0]
mac("DataWallMinutes", f"{gen['metrics.wall_seconds'] / 60:.1f}")
runs = {"Simulator verification (Sec.~V-A)": ["00_verification", "run " + short(ver.mlflow_run_id.iloc[0])],
        "Data generation and hashes (Sec.~IV-A, Fig.~\\ref{fig:dispersion})": ["01_data", "run " + short(gen.run_id)]}

# ---------------------------------------------------------------- Table I: inputs
rows_in = [("Total impulse factor", "1", f"{SIG0['I_scale']:g}", "normal ($I=6026$~N\\,s)"),
           ("Burn-time factor", "1", f"{SIG0['tb_scale']:g}", "normal ($t_b=3.9$~s)"),
           ("Thrust misalignment $\\delta$ [deg]", "0", f"{SIG0['mis']:g}", "half-normal"),
           ("Misalignment azimuth $\\varphi$ [deg]", "--", "--", "uniform $[0,360)$, not scaled"),
           ("Dry mass [kg]", f"{NOM['m_dry']:g}", f"{SIG0['m_dry']:g}", "normal"),
           ("Drag-coefficient factor", "1", f"{SIG0['Cd_scale']:g}", f"normal ($C_D={NOM['Cd']:g}$)"),
           ("Rail elevation [deg]", f"{NOM['elev']:g}", f"{SIG0['elev']:g}", "normal"),
           ("Rail azimuth [deg]", f"{NOM['azim']:g}", f"{SIG0['azim']:g}", "normal"),
           ("Wind speed at 10 m [m/s]", f"{NOM['W10']:g}", f"{SIG0['W10']:g}", "normal, $\\ge 0$"),
           ("Wind heading $\\psi$ [deg]", f"{NOM['Wdir']:g}", f"{SIG0['Wdir']:g}", "normal"),
           ("Wind-shear exponent $a$", f"{NOM['alpha']:g}", f"{SIG0['alpha']:g}", "normal, $\\ge 0.02$"),
           ("Sea-level temperature [K]", f"{NOM['T0']:g}", f"{SIG0['T0']:g}", "normal")]
t = ["\\begin{table}[t]", "\\centering", "\\caption{\\normalfont Uncertain Inputs. Each standard deviation $\\sigma_0$ is multiplied by the scale $s$.}",
     "\\label{tab:inputs}", "\\footnotesize", "\\setlength{\\tabcolsep}{3pt}", "\\begin{tabular}{@{}lcc l@{}}", "\\toprule",
     "Input & Nominal & $\\sigma_0$ & Distribution \\\\", "\\midrule"]
t += [" & ".join(r) + " \\\\" for r in rows_in]
t += ["\\bottomrule", "\\end{tabular}",
      f"\\\\[2pt]\\parbox{{\\columnwidth}}{{\\scriptsize Fixed: propellant mass {NOM['m_prop']:g}~kg, diameter {NOM['d']:g}~m, rail length {NOM['rail_len']:g}~m.}}",
      "\\end{table}"]
(TABLES / "tab_inputs.tex").write_text("\n".join(t))

# ---------------------------------------------------------------- Table II: RQ1
q = pd.read_csv(R / "rq1_surrogates.csv")
MODELS = ["OLS", "Ridge", "Lasso", "LightGBM", "MLP"]
q["sig"] = (q.e2_ci_lo_pct > 0) | (q.e2_ci_hi_pct < 0)
t = ["\\begin{table*}[t]", "\\centering",
     "\\caption{\\normalfont RQ1 Results on the 20{,}000-Run Reference Pool. Accuracy of the predicted impact point (mean $R^2$ of the two coordinates), "
     "relative bias of the surrogate-only CEP (E2) and correlation $\\rho$ of the indicators $\\mathbf 1\\{R\\le\\mathrm{CEP}\\}$ and "
     "$\\mathbf 1\\{\\tilde R\\le\\mathrm{CEP}\\}$. All models are trained on the same 1{,}000 runs. $^\\dagger$: the 95\\% bootstrap "
     "interval of the bias excludes zero.}", "\\label{tab:rq1}", "\\footnotesize", "\\setlength{\\tabcolsep}{4.5pt}",
     "\\begin{tabular}{@{}l cccc c cccc c cccc@{}}", "\\toprule",
     " & \\multicolumn{4}{c}{$R^2$} && \\multicolumn{4}{c}{E2 CEP bias [\\%]} && \\multicolumn{4}{c}{$\\rho$} \\\\",
     "\\cmidrule{2-5}\\cmidrule{7-10}\\cmidrule{12-15}",
     "Model & " + " & ".join(f"$s={s:g}$" for s in SC) + " && " + " & ".join(f"$s={s:g}$" for s in SC)
     + " && " + " & ".join(f"$s={s:g}$" for s in SC) + " \\\\", "\\midrule"]
for m in MODELS:
    g = q[q.model == m].set_index("scale")
    r2s = [f3(g.loc[s, "r2_mean"]) for s in SC]
    bs = [sgn(g.loc[s, "e2_bias_pct"]) + ("$^\\dagger$" if g.loc[s, "sig"] else "") for s in SC]
    rh = [f2(g.loc[s, "rho"]) for s in SC]
    t.append(f"{m} & " + " & ".join(r2s) + " && " + " & ".join(bs) + " && " + " & ".join(rh) + " \\\\")
t += ["\\midrule", "Reference CEP [m] & " + " & ".join(f"{q[q.scale == s].cep_ref.iloc[0]:.0f}" for s in SC)
      + " &&&&&&&&& \\\\", "\\bottomrule", "\\end{tabular}", "\\end{table*}"]
(TABLES / "tab_rq1.tex").write_text("\n".join(t))
runs["RQ1 accuracy, E2 bias, $\\rho$, permutation importance (Table~\\ref{tab:rq1})"] = ["02_rq1_surrogates", "20 runs, one per scale and model (e.g. " + short(q.mlflow_run_id.iloc[0]) + ")"]

lin4 = q[(q.scale == 4.0) & q.model.isin(["OLS", "Ridge", "Lasso"])]
mac("LinBiasSfourLo", f"{abs(lin4.e2_bias_pct).min():.0f}")
mac("LinBiasSfourHi", f"{abs(lin4.e2_bias_pct).max():.0f}")
mac("LinRtwoSfour", f2(lin4.r2_mean.mean()))
mac("LinRtwoShalf", f3(q[(q.scale == 0.5) & q.model.isin(["OLS", "Ridge", "Lasso"])].r2_mean.mean()))
SKEY = {0.5: "Shalf", 1.0: "Sone", 2.0: "Stwo", 4.0: "Sfour"}
for s in SC:
    for m in MODELS:
        row = q[(q.scale == s) & (q.model == m)].iloc[0]
        key = f"{m}{SKEY[s]}"
        mac(f"Rtwo{key}", f3(row.r2_mean))
        mac(f"Bias{key}", sgn(row.e2_bias_pct, 1) + "\\%")
        mac(f"BiasLo{key}", sgn(row.e2_ci_lo_pct, 1))
        mac(f"BiasHi{key}", sgn(row.e2_ci_hi_pct, 1))
        mac(f"Rho{key}", f2(row.rho))
        mac(f"AbsBias{key}", f1(abs(row.e2_bias_pct)) + "\\%")
        mac(f"Rmse{key}", f"{row.rmse_ref:.0f}")
acc = q[q.model.isin(["LightGBM", "MLP"])]
mac("AccRtwoMin", f3(acc.r2_mean.min()))
mac("AccBiasMax", f1(acc.e2_bias_pct.abs().max()) + "\\%")
mac("CEPrefShalf", f"{q[q.scale == 0.5].cep_ref.iloc[0]:.0f}")
mac("CEPrefSfour", f"{q[q.scale == 4.0].cep_ref.iloc[0]:.0f}")

# permutation importance: turn "MSE grew by x %" into a share of the impact variance,
# which is easier to compare between scales
pi = pd.read_csv(R / "rq1_permutation_importance.csv")
top = {}
for s in SC:
    rf = load_pool(s, "ref").iloc[:5000]
    Y = rf[["x", "y"]].to_numpy()
    var_tot = np.mean(np.sum((Y - Y.mean(0)) ** 2, 1))
    for m in ("OLS", "MLP"):
        pr = pd.read_parquet(R / "preds" / f"{C.scale_tag(s)}_{m}.parquet")
        P = pr[pr.pool == "ref"][["xhat", "yhat"]].to_numpy()[:5000]
        mse = np.mean(np.sum((P - Y) ** 2, 1))
        sel = (pi.scale == s) & (pi.model == m)
        pi.loc[sel, "dR2"] = pi.loc[sel, "rel_mse_increase"] * mse / var_tot
pi.to_csv(R / "rq1_permutation_importance_dR2.csv", index=False)
mlp = pi[pi.model == "MLP"].pivot_table(index="group", columns="scale", values="dR2")
order = mlp[4.0].sort_values(ascending=False).index.tolist()
tops = {s_: set(mlp[s_].sort_values(ascending=False).index[:3]) for s_ in SC}
assert all(v == tops[4.0] for v in tops.values()), tops      # same top-3 set at every scale
names = {"W10": "wind speed", "Wdir": "wind heading", "elev": "rail elevation", "Cd_scale": "drag coefficient"}
top3 = [names.get(g, g) for g in ("W10", "Wdir", "elev") if g in tops[4.0]]
mac("TopThree", ", ".join(top3[:-1]) + " and " + top3[-1])
mac("WindShareMLPSfour", f"{(mlp.loc['W10', 4.0] + mlp.loc['Wdir', 4.0]) / mlp[4.0].clip(lower=0).sum() * 100:.0f}\\%")

# ---------------------------------------------------------------- Table III: repeated CV (if available)
cvp = R / "rq1_repeated_cv.csv"
if cvp.exists():
    cv = pd.read_csv(cvp)
    t = ["\\begin{table}[t]", "\\centering",
         "\\caption{\\normalfont $10\\times5$ Repeated Cross-Validation Inside the Training Pool (Nested Tuning). Mean test RMSE of the impact point [m]. "
         "Bold: best model per scale. Other entries are marked $^{*}$ when they are worse than the best after the corrected resampled $t$-test and Holm's correction ($p<0.05$).}",
         "\\label{tab:cv}", "\\footnotesize", "\\setlength{\\tabcolsep}{5pt}", "\\begin{tabular}{@{}l cccc@{}}", "\\toprule",
         "Model & " + " & ".join(f"$s={s:g}$" for s in SC) + " \\\\", "\\midrule"]
    for m in MODELS:
        cells = []
        for s in SC:
            r = cv[(cv.scale == s) & (cv.model == m)].iloc[0]
            v = f"{r.cv_rmse_mean:.1f}"
            if r.best_model == m:
                v = f"\\textbf{{{v}}}"
            elif r.p_holm < 0.05:
                v += "$^{*}$"
            cells.append(v)
        t.append(f"{m} & " + " & ".join(cells) + " \\\\")
    t += ["\\bottomrule", "\\end{tabular}", "\\end{table}"]
    (TABLES / "tab_cv.tex").write_text("\n".join(t))
    runs["RQ1 repeated CV (Table~\\ref{tab:cv})"] = ["02b_rq1_repeated_cv", "runs " + ", ".join(short(r) for r in cv.mlflow_run_id.unique())]
    def sci(v):
        e = int(np.floor(np.log10(v)))
        return f"${v / 10 ** e:.1f}\\times10^{{{e}}}$"
    bests = cv.groupby("scale").best_model.first()
    mac("CVBestAll", bests.iloc[0] if bests.nunique() == 1 else "different models")
    mac("CVMaxPAll", sci(cv.p_holm.max()))
    mac("CVAllSig", "yes" if (cv.p_holm.dropna() < 0.05).all() else "no")
    for s in SC:
        mac(f"CVMLP{SKEY[s]}", f"{cv[(cv.scale == s) & (cv.model == 'MLP')].cv_rmse_mean.iloc[0]:.0f}")
    for s in SC:
        b = cv[cv.scale == s].best_model.iloc[0]
        key = SKEY[s]
        mac(f"CVBest{key}", b)
        rest = cv[(cv.scale == s) & (cv.model != b)]
        mac(f"CVMaxP{key}", f"{rest.p_holm.max():.3g}")
        second = rest.sort_values("cv_rmse_mean").iloc[0]
        mac(f"CVSecond{key}", second.model)
        mac(f"CVSecondP{key}", f"{second.p_holm:.2g}" if second.p_holm >= 1e-3 else "<0.001")
else:
    (TABLES / "tab_cv.tex").write_text("% repeated CV pending\n")

# ---------------------------------------------------------------- CEP estimators
ce = pd.read_csv(R / "cep_estimators.csv")
ce["surrogate"] = ce["surrogate"].fillna("")
main = ce[(ce.n > 0) & ((ce.surrogate == "") | (ce.surrogate == "LightGBM"))]
EST = [("E1", "E1 plain MC"), ("Gauss", "Gaussian fit"), ("E2", "E2 surrogate only"), ("PPI", "PPI ($\\beta=1$)"),
       ("E3", "E3 (prelim.)")]
t = ["\\begin{table*}[t]", "\\centering",
     "\\caption{\\normalfont CEP Estimators with $n=100$ Simulator Runs. 200 repetitions; surrogate: LightGBM trained on the separate 1{,}000-run pool. "
     "Bias and RMSE in \\% of the reference CEP; $\\times$: equivalent-sample speed-up $\\mathrm{MSE(E1)}/\\mathrm{MSE}$ (95\\% bootstrap interval in brackets). "
     "E2 has no sampling variance: its error is a fixed bias that does not shrink with more runs, so no speed-up is given. "
     "All differences in squared error to E1 are significant (paired Wilcoxon, Holm, $p<0.001$).}",
     "\\label{tab:cep}", "\\footnotesize", "\\setlength{\\tabcolsep}{2.6pt}",
     "\\begin{tabular}{@{}l " + " c ".join(["ccc"] * 4) + "@{}}", "\\toprule",
     " & " + " && ".join(f"\\multicolumn{{3}}{{c}}{{$s={s:g}$}}" for s in SC) + " \\\\",
     "\\cmidrule{2-4}\\cmidrule{6-8}\\cmidrule{10-12}\\cmidrule{14-16}",
     "Estimator & " + " && ".join(["Bias & RMSE & $\\times$"] * 4) + " \\\\", "\\midrule"]
for k, label in EST:
    cells = []
    for s in SC:
        r = main[(main.scale == s) & (main.n == 100) & (main.estimator == k)].iloc[0]
        if k == "E1":
            sp = "1"
        elif k == "E2":
            sp = "--"
        else:
            sp = f"{r.speedup:.1f}\\,[{r.speedup_lo:.1f}, {r.speedup_hi:.1f}]"
        cells.append(f"{sgn(r.bias_pct)} & {r.rmse_pct:.1f} & {sp}")
    t.append(label + " & " + " && ".join(cells) + " \\\\")
t += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
(TABLES / "tab_cep.tex").write_text("\n".join(t))
runs["CEP estimators (Table~\\ref{tab:cep}, Figs.~\\ref{fig:cep}, \\ref{fig:speedup})"] = ["03_cep_estimators", "runs " + ", ".join(short(r) for r in ce.mlflow_run_id.unique())]

c100 = main[main.n == 100]
e1 = c100[c100.estimator == "E1"].set_index("scale")
mac("EoneRmseLo", f1(e1.rmse_pct.min()))
mac("EoneRmseHi", f1(e1.rmse_pct.max()))
ga = c100[c100.estimator == "Gauss"].set_index("scale")
mac("GaussSpeedLo", f1(ga.loc[[0.5, 1.0, 2.0], "speedup"].min()))
mac("GaussSpeedHi", f1(ga.loc[[0.5, 1.0, 2.0], "speedup"].max()))
mac("GaussBiasSfour", sgn(ga.loc[4.0, "bias_pct"]) + "\\%")
mac("GaussSpeedSfour", f2(ga.loc[4.0, "speedup"]))
g500 = main[(main.n == 500) & (main.estimator == "Gauss")].set_index("scale")
mac("GaussRmseSfourNfive", f1(g500.loc[4.0, "rmse_pct"]))
e1_500 = main[(main.n == 500) & (main.estimator == "E1")].set_index("scale")
mac("EoneRmseSfourNfive", f1(e1_500.loc[4.0, "rmse_pct"]))
pp = c100[c100.estimator == "PPI"].set_index("scale")
mac("PPISpeedLo", f1(pp.speedup.min()))
mac("PPISpeedHi", f1(pp.speedup.max()))
mac("PPIRmseLo", f1(pp.rmse_pct.min()))
mac("PPIBiasMax", f1(pp.bias_pct.abs().max()))
mac("PPIRmseHi", f1(pp.rmse_pct.max()))
e3 = c100[c100.estimator == "E3"].set_index("scale")
mac("EthreeSpeedLo", f1(e3.speedup.min()))
mac("EthreeSpeedHi", f1(e3.speedup.max()))
ppi_all = ce[(ce.n == 100) & (ce.estimator == "PPI")]
mac("PPIBestSpeedup", f"{ppi_all.speedup.max():.0f}")
mac("PPIBestSurr", ppi_all.sort_values("speedup").iloc[-1].surrogate)
mac("PPIBestScale", f"{ppi_all.sort_values('speedup').iloc[-1].scale:g}")
lin_ppi4 = ppi_all[(ppi_all.scale == 4.0) & ppi_all.surrogate.isin(["OLS", "Ridge", "Lasso"])]
mac("PPILinSfourLo", f2(lin_ppi4.speedup.min()))
mac("PPILinSfourHi", f2(lin_ppi4.speedup.max()))
e2_500 = main[(main.n == 500)].set_index(["scale", "estimator"])
mac("PPIRmseStwoNfive", f1(e2_500.loc[(2.0, "PPI"), "rmse_pct"]))
mac("EtwoRmseStwo", f1(e2_500.loc[(2.0, "E2"), "rmse_pct"]))

# predicted vs measured speed-up (Fig. 3)
pred = ce[ce.n < 0][["scale", "surrogate", "rho", "pred_gain_e3", "pred_gain_ppi"]]
meas = ce[(ce.n == 100) & ce.estimator.isin(["PPI", "E3"])][["scale", "surrogate", "estimator", "speedup"]]
pm = meas.merge(pred, on=["scale", "surrogate"])
pm["pred"] = np.where(pm.estimator == "E3", pm.pred_gain_e3, pm.pred_gain_ppi)
pm["logratio"] = np.log(pm.speedup / pm.pred)
mac("PredMedianErr", f"{100 * np.median(np.abs(np.exp(pm.logratio) - 1)):.0f}\\%")
mac("PredCorr", f2(np.corrcoef(np.log(pm.pred), np.log(pm.speedup))[0, 1]))
pm["mlflow_run_id"] = pm.scale.map(ce.groupby("scale").mlflow_run_id.first())   # run behind each row
pm.to_csv(R / "speedup_pred_vs_measured.csv", index=False)

# ---------------------------------------------------------------- Regions
rg = pd.read_csv(R / "regions.csv")
a01 = rg[rg.alpha == 0.01]
t = ["\\begin{table*}[t]", "\\centering",
     "\\caption{\\normalfont 99\\% Impact Regions ($\\alpha=0.01$). 200 calibration draws per setting. Cov.: mean coverage on the reference pool [\\%] "
     "(5th percentile over draws in parentheses); Area: mean area relative to C1 with the same $n$. C1 with $n=20{,}000$ is fitted to the whole "
     "estimation pool and shows the effect of the Gaussian assumption alone. A reference-pool coverage of 99\\% has a Clopper--Pearson half-width of about 0.14 points.}",
     "\\label{tab:regions}", "\\footnotesize", "\\setlength{\\tabcolsep}{4pt}",
     "\\begin{tabular}{@{}ll " + " c ".join(["cc"] * 4) + "@{}}", "\\toprule",
     " & & " + " && ".join(f"\\multicolumn{{2}}{{c}}{{$s={s:g}$}}" for s in SC) + " \\\\",
     "\\cmidrule{3-4}\\cmidrule{6-7}\\cmidrule{9-10}\\cmidrule{12-13}",
     "Region & $n$ & " + " && ".join(["Cov. & Area"] * 4) + " \\\\", "\\midrule"]
for meth, n in (("C1", 20000), ("C1", 200), ("C2", 200), ("C1", 500), ("C2", 500)):
    cells = []
    for s in SC:
        r = a01[(a01.scale == s) & (a01.method == meth) & (a01.n == n)].iloc[0]
        cov = f"{100 * r.coverage_mean:.2f}" + ("" if np.isnan(r.coverage_p5) else f" ({100 * r.coverage_p5:.1f})")
        area = "1" if meth == "C1" else f"{r.area_ratio_vs_C1:.2f}"
        if n == 20000:
            area = "--"
        cells.append(f"{cov} & {area}")
    name = {"C1": "C1 Gaussian", "C2": "C2 conformal"}[meth]
    t.append(f"{name} & {n:,}".replace(",", "{,}") + " & " + " && ".join(cells) + " \\\\")
t += ["\\bottomrule", "\\end{tabular}", "\\end{table*}"]
(TABLES / "tab_regions.tex").write_text("\n".join(t))
runs["Impact regions (Table~\\ref{tab:regions})"] = ["04_regions", "runs " + ", ".join(short(r) for r in rg.mlflow_run_id.unique())]
big4 = a01[(a01.scale == 4.0) & (a01.n == 20000)].iloc[0]
mac("CoverCOneBigSfour", f"{100 * big4.coverage_mean:.1f}\\%")
mac("OutsideCOneBigSfour", f"{100 * (1 - big4.coverage_mean):.1f}\\%")
c1_4 = a01[(a01.scale == 4.0) & (a01.method == "C1") & (a01.n.isin([200, 500]))]
mac("COneSfourShareBelowMin", f"{100 * c1_4.share_below.min():.0f}\\%")
mac("COneSfourShareLo", f"{100 * c1_4.share_lo.min():.1f}\\%")
_pmax = a01[(a01.method == "C2")].p_area.max()
mac("AreaPbound", f"$p<10^{{{int(np.floor(np.log10(_pmax))) + 1}}}$")
mac("COneSfourCovLo", f"{100 * c1_4.coverage_mean.min():.1f}\\%")
mac("COneSfourCovHi", f"{100 * c1_4.coverage_mean.max():.1f}\\%")
c2_4 = a01[(a01.scale == 4.0) & (a01.method == "C2")]
mac("CTwoSfourCovLo", f"{100 * c2_4.coverage_mean.min():.1f}\\%")
mac("CTwoSfourCovHi", f"{100 * c2_4.coverage_mean.max():.1f}\\%")
mac("CTwoSfourAreaLo", f"{100 * (c2_4.area_ratio_vs_C1.min() - 1):.0f}\\%")
mac("CTwoSfourAreaHi", f"{100 * (c2_4.area_ratio_vs_C1.max() - 1):.0f}\\%")
c2_lo = a01[(a01.scale < 4.0) & (a01.method == "C2")]
mac("CTwoAreaSmallLo", f"{100 * (c2_lo.area_ratio_vs_C1.min() - 1):.0f}\\%")
mac("CTwoAreaSmallHi", f"{100 * (c2_lo.area_ratio_vs_C1.max() - 1):.0f}\\%")
c1_small = a01[(a01.scale < 4.0) & (a01.method == "C1") & (a01.n.isin([200, 500]))]
mac("COneSmallCovLo", f"{100 * c1_small.coverage_mean.min():.2f}\\%")
mac("COneSmallCovHi", f"{100 * c1_small.coverage_mean.max():.2f}\\%")
mac("COneSmallBelowLo", f"{100 * c1_small.share_below.min():.0f}\\%")
mac("COneSmallBelowHi", f"{100 * c1_small.share_below.max():.0f}\\%")
c2_all = a01[a01.method == "C2"]
mac("CTwoBelowLo", f"{100 * c2_all.share_below.min():.0f}\\%")
mac("CTwoBelowHi", f"{100 * c2_all.share_below.max():.0f}\\%")
from scipy.stats import beta as _beta  # noqa: E402

for n_ in (200, 500):
    k_ = int(np.ceil((n_ + 1) * 0.99))
    mac("ConfBelow" + {200: "Two", 500: "Five"}[n_], f"{100 * _beta.cdf(0.99, k_, n_ + 1 - k_):.0f}\\%")
Y4 = load_pool(4.0, "ref")[["x", "y"]].to_numpy()
e4 = GaussianEllipse(load_pool(4.0, "est")[["x", "y"]].to_numpy(), 0.01)
out4 = Y4[~e4.contains(Y4)] - e4.mu
mac("MissedWestShare", f"{100 * np.mean(out4[:, 0] < 0):.0f}\\%")
a10 = rg[(rg.alpha == 0.10) & (rg.n.isin([200, 500]))]
mac("NinetyCovLo", f"{100 * a10.coverage_mean.min():.1f}\\%")
mac("NinetyCovHi", f"{100 * a10.coverage_mean.max():.1f}\\%")

# ---------------------------------------------------------------- Figure 1: dispersion and the Gaussian ellipse
fig, axes = plt.subplots(1, 2, figsize=(3.5, 1.85))
for ax, s in zip(axes, (0.5, 4.0)):
    rf = load_pool(s, "ref")
    Y = rf[["x", "y"]].to_numpy() / 1000
    es = load_pool(s, "est")[["x", "y"]].to_numpy() / 1000
    ell = GaussianEllipse(es, 0.01)
    inside = ell.contains(Y)
    sub = np.random.default_rng(0).choice(len(Y), 4000, replace=False)
    ax.scatter(Y[sub][inside[sub], 0], Y[sub][inside[sub], 1], s=1.2, color=SLOT[0], alpha=0.35, lw=0, rasterized=True)
    ax.scatter(Y[~inside, 0], Y[~inside, 1], s=3.0, color=SLOT[1], lw=0, rasterized=True)
    th = np.linspace(0, 2 * np.pi, 400)
    L = np.linalg.cholesky(ell.S)
    pts = ell.mu + (np.sqrt(ell.q) * np.stack([np.cos(th), np.sin(th)], 1)) @ L.T
    ax.plot(pts[:, 0], pts[:, 1], color=INK, lw=1.0)
    ax.set_aspect("equal", adjustable="datalim")
    ax.set_title(f"$s={s:g}$: {100 * (~inside).mean():.1f}% outside", color=INK)
    ax.set_xlabel("East [km]")
    ax.plot(0, 0, marker="+", color=INK, ms=6, mew=1.0)
axes[0].set_ylabel("North [km]")
fig.tight_layout(pad=0.3, w_pad=0.6)
fig.savefig(FIG / "fig_dispersion.pdf")
plt.close(fig)

# ---------------------------------------------------------------- Figure 2: CEP RMSE vs n
style = {"E1": (SLOT[0], "o", "-"), "Gauss": (SLOT[1], "s", "--"), "E2": (SLOT[2], None, ":"),
         "PPI": (SLOT[3], "^", "-"), "E3": (SLOT[4], "v", "-.")}
labels = {"E1": "E1 plain MC", "Gauss": "Gaussian fit", "E2": "E2 surrogate only", "PPI": "PPI ($\\beta=1$)", "E3": "E3 (prelim.)"}
fig, axes = plt.subplots(1, 4, figsize=(7.16, 1.75), sharey=True)
for ax, s in zip(axes, SC):
    for k in ("E1", "Gauss", "E2", "PPI", "E3"):
        d = main[(main.scale == s) & (main.estimator == k)].sort_values("n")
        col, mk, ls = style[k]
        ax.plot(d.n, d.rmse_pct, color=col, marker=mk, ms=3.5, ls=ls, label=labels[k],
                mec="white", mew=0.5)
    ax.set_xscale("log")
    ax.set_xticks(C.N_EST)
    ax.set_xticklabels([str(n) for n in C.N_EST])
    ax.minorticks_off()
    ax.set_title(f"$s={s:g}$", color=INK)
    ax.set_xlabel("simulator runs $n$")
axes[0].set_ylabel("CEP RMSE [% of CEP]")
axes[0].set_ylim(0, None)
h, l = axes[0].get_legend_handles_labels()
fig.legend(h, l, loc="upper center", ncol=5, bbox_to_anchor=(0.5, 1.04))
fig.tight_layout(pad=0.3, rect=(0, 0, 1, 0.88))
fig.savefig(FIG / "fig_cep_rmse.pdf", bbox_inches="tight")
plt.close(fig)

# ---------------------------------------------------------------- Figure 3: predicted vs measured speed-up
grp = {"OLS": "linear", "Ridge": "linear", "Lasso": "linear", "LightGBM": "LightGBM", "MLP": "MLP"}
gcol = {"linear": SLOT[0], "LightGBM": SLOT[1], "MLP": SLOT[2]}
fig, ax = plt.subplots(figsize=(3.5, 2.3))
lim = (0.8, 25)
ax.plot(lim, lim, color=INK2, lw=0.8, ls="--")
ax.text(12.5, 9.6, "measured = predicted", color=INK2, fontsize=6.5, rotation=33, ha="center", va="top")
for (est, mk, face) in (("PPI", "o", None), ("E3", "^", "white")):
    for gname in ("linear", "LightGBM", "MLP"):
        d = pm[(pm.estimator == est) & (pm.surrogate.map(grp) == gname)]
        ax.scatter(d.pred, d.speedup, s=22, marker=mk, color=gcol[gname] if face is None else "white",
                   edgecolors=gcol[gname], linewidths=1.0, label=f"{est}, {gname}", zorder=3)
ax.set_xscale("log")
ax.set_yscale("log")
ax.set_xlim(*lim)
ax.set_ylim(*lim)
ticks = [1, 2, 5, 10, 20]
ax.set_xticks(ticks); ax.set_xticklabels([str(v) for v in ticks])
ax.set_yticks(ticks); ax.set_yticklabels([str(v) for v in ticks])
ax.minorticks_off()
ax.set_xlabel("predicted speed-up from $\\rho$ (reference pool)")
ax.set_ylabel("measured speed-up ($n=100$)")
ax.legend(loc="upper left", ncol=2, fontsize=6.5, handletextpad=0.2, columnspacing=0.8)
fig.tight_layout(pad=0.3)
fig.savefig(FIG / "fig_speedup.pdf")
plt.close(fig)

# ---------------------------------------------------------------- run table and numbers
t = ["Every number in the tables and figures comes from a results file that stores the MLflow run ID that produced it "
     "(\\texttt{results/*.csv}, tracking store \\texttt{mlflow.db}). The runs behind each result (first 8 characters of the IDs) are:",
     "\\begin{itemize}[leftmargin=1.2em]", "\\scriptsize"]
for k, (exp, ids) in runs.items():
    t.append(f"\\item {k}: experiment \\texttt{{{exp.replace('_', chr(92) + '_')}}}, {ids}")
t += ["\\end{itemize}"]
(TABLES / "tab_runs.tex").write_text("\n".join(t))
(TABLES / "numbers.tex").write_text("% generated by scripts/05_make_tables_figures.py -- do not edit\n" +
                                   "\n".join(f"\\newcommand{{\\{k}}}{{{v}}}" for k, v in sorted(macros.items())) + "\n")
print(f"{len(macros)} macros; tables and figures written")
