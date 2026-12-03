"""Step 1: generate all simulation pools and save their SHA-256 hashes.

For every scale: train (1,000 runs), est (20,000) and ref (20,000).
The 100,000 surrogate-only inputs are not saved; data.surrogate_inputs(s)
rebuilds them from the seed whenever needed.
s = 3 is written to data/heldout/ and stays closed until the final test.
Takes about 4 minutes on two CPU cores.
"""
import json
import time
from multiprocessing import Pool

from cepsur import config as C
from cepsur import tracking as T
from cepsur.data import make_pool, pool_path, sha256


def job(args):
    s, pool = args
    t0 = time.perf_counter()
    df = make_pool(s, pool)
    path = pool_path(s, pool)
    path.parent.mkdir(parents=True, exist_ok=True)
    df.to_parquet(path, index=False)
    return s, pool, str(path.relative_to(C.DATA)), len(df), time.perf_counter() - t0


if __name__ == "__main__":
    tasks = [(s, p) for s in C.SCALES + C.HELDOUT for p in C.SIMULATED_POOLS]
    tasks.sort(key=lambda t: -C.POOLS[t[1]])            # start the big pools first so both cores stay busy
    with T.run("01_data", "generate_pools", {"scales": C.SCALES, "heldout": C.HELDOUT,
                                              "pool_sizes": C.POOLS, "dt": C.DT}) as run:
        t0 = time.perf_counter()
        with Pool(2) as pool:
            out = pool.map(job, tasks, chunksize=1)
        manifest = {}
        for s, p, rel, n, sec in sorted(out):
            manifest[rel] = dict(scale=s, pool=p, rows=n, seconds=round(sec, 1),
                                 sha256=sha256(C.DATA / rel), sealed=s in C.HELDOUT)
            print(f"{rel:28s} rows={n:6d}  {sec:6.1f}s  sha256={manifest[rel]['sha256'][:12]}")
        (C.DATA / "MANIFEST.json").write_text(json.dumps(manifest, indent=1))
        T.log_metrics({"total_runs": sum(m["rows"] for m in manifest.values()),
                       "wall_seconds": time.perf_counter() - t0})
        import mlflow
        mlflow.log_artifact(str(C.DATA / "MANIFEST.json"))
        print("total simulator runs:", sum(m["rows"] for m in manifest.values()),
              "| wall time", round(time.perf_counter() - t0), "s | run", run.info.run_id)
