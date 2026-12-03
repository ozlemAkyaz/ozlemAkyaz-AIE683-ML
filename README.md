# How far can ML surrogates be trusted in Monte Carlo dispersion analysis?

Code for the AEI683 Machine Learning term project (Özlem Akyaz): unbiased CEP estimates and
conformal impact regions when ML surrogates are used next to a trajectory simulator.

The study varies one thing, a scale `s` on all input uncertainties, and asks:

* **RQ1** How large is the CEP bias of a surrogate used on its own, and how fast does surrogate accuracy degrade as `s` grows?
* **RQ2** Used as a control variate instead, how many simulator runs does the surrogate save, and can the saving be predicted from the correlation ρ?
* **RQ3** How often does the Gaussian 99 % ellipse miss its coverage, and can conformal calibration fix it at a similar area?

This version (progress report, Week 10) contains the verified simulator, the data pools, RQ1 and the
baselines for RQ2/RQ3. E3 is included only as a preliminary check; C3, the decision rule, the
ablations and the held-out test follow.

## Run everything

Requires [uv](https://docs.astral.sh/uv/). All dependencies are pinned in `uv.lock`.

```bash
uv sync                                   # creates .venv from uv.lock
uv run pytest -q                          # unit tests (simulator, estimators, statistics)
uv run python scripts/00_verify_simulator.py   # vacuum solutions, ISA, time-step halving   (~1 min)
uv run python scripts/01_generate_data.py      # 205,000 seeded runs + SHA-256 manifest     (~4 min, 2 cores)
uv run python scripts/02_rq1_surrogates.py     # RQ1: 5 surrogates x 4 scales               (~6 min)
uv run python scripts/02b_rq1_repeated_cv.py   # 10x5 repeated CV with nested tuning        (~35 min)
uv run python scripts/03_cep_baselines.py      # CEP estimators, 200 repetitions            (~2 min)
uv run python scripts/04_region_baselines.py   # C1 vs C2 regions, 200 repetitions          (~1 min)
uv run python scripts/05_make_tables_figures.py   # tables and numbers -> results/tables/, figures -> figures/
uv run python scripts/06_relative_mlflow_paths.py # makes the artifact paths in mlflow.db relative
```

Times are for two CPU cores; no GPU is needed. `run_all.sh` runs the same sequence.

## Leakage control

| Pool (per scale) | Size | Used for |
|---|---|---|
| `train` | 1,000 runs | fitting **and** tuning every surrogate (5-fold CV inside this pool only) |
| `est` | 20,000 runs | drawing the n paired runs and the calibration impacts (redrawn in each of 200 repetitions) |
| `ref` | 20,000 runs | the truth: reference CEP and coverage. Never used for fitting or tuning |
| `surr` | 100,000 inputs | evaluated only by the surrogate (not stored, regenerated from its seed) |

* Every pool has its own random stream: `SeedSequence([6832026, round(10*s), pool_code])`.
* The held-out scale `s = 3` is generated but **sealed**: `data/MANIFEST.json` records its SHA-256 hashes and
  `cepsur.data.load_pool` refuses to open it unless `CEPSUR_UNSEAL=1` is set, which happens once, after the
  decision rule is fixed.
* Estimator grids are built from the n runs and the surrogate pool only.

## Experiment tracking

Every script logs to MLflow (`mlflow.db`, SQLite; run artifacts in `mlruns/`). Each results file in `results/`
has a `mlflow_run_id` column with the run that produced every row, and the report's appendix lists the runs
behind each table and figure. Artifact paths are stored relative to the repo, so run the UI from the repo folder:

```bash
uv run mlflow ui --backend-store-uri sqlite:///mlflow.db
```

## Layout

```
src/cepsur/        simulator (sim3dof.py), data pools (data.py), features, surrogates,
                   CEP estimators, regions, statistics, MLflow helpers, config (seeds, sizes)
scripts/           one script per step (00-05)
tests/             unit tests
data/              generated pools (Parquet) + MANIFEST.json with SHA-256 hashes
results/           CSV results with MLflow run IDs; preds/ holds surrogate predictions
figures/           figures used in the report
results/tables/    LaTeX tables and numbers.tex used in the report (made by step 5)
```

## Licence

Code: MIT. Generated data: CC BY 4.0. Nominal rocket parameters follow the RocketPy example rocket (RocketPy is MIT-licensed).
