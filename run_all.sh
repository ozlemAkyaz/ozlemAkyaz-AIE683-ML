#!/usr/bin/env bash
# Full pipeline, from an empty data/ and results/ to the tables, figures and numbers of the report.
set -euo pipefail
cd "$(dirname "$0")"
uv sync
uv run pytest -q
for s in 00_verify_simulator 01_generate_data 02_rq1_surrogates 02b_rq1_repeated_cv 03_cep_baselines 04_region_baselines 05_make_tables_figures 06_relative_mlflow_paths; do
  echo "== $s"; uv run python scripts/$s.py
done
