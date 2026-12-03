"""Step 0: check the simulator before using it.

Four checks: ISA density against the table, a vacuum coast against the
parabola, a vacuum vertical flight against the rocket equation, and halving the
time step on 2,000 random inputs. Results go to results/verification.csv.
"""
import sys
import time

import numpy as np
import pandas as pd

sys.path.insert(0, "tests")
from cepsur import config as C  # noqa: E402
from cepsur import tracking as T  # noqa: E402
from cepsur.sim3dof import G, isa_density, nominal_impact, nominal_inputs, sample, simulate  # noqa: E402
from test_sim import vertical_vacuum_apogee  # noqa: E402

rows = []
with T.run("00_verification", "simulator_checks", {"dt_study": C.DT}) as run:
    # 1) density at 0, 1000 and 3000 m vs. the standard atmosphere table
    for z, ref in [(0.0, 1.2250), (1000.0, 1.1117), (3000.0, 0.9093)]:
        rho = isa_density(np.array([z]), np.array([288.15]))[0]
        rows.append(dict(check="ISA density", case=f"z={z:g} m", value=rho, reference=ref,
                         rel_error=(rho - ref) / ref))
    # 2) no drag, no thrust: range must match v0^2 sin(2 theta) / g
    for th_deg in (30.0, 60.0):
        v0, th = 200.0, np.deg2rad(th_deg)
        imp, apo, tof = simulate(nominal_inputs(), dt=C.DT, drag=False, thrust=False, wind=False,
                                 r0=np.zeros((1, 3)), v0=np.array([[v0 * np.cos(th), 0, v0 * np.sin(th)]]))
        ref = v0 ** 2 * np.sin(2 * th) / G
        rows.append(dict(check="vacuum coast range", case=f"theta={th_deg:g} deg, dt={C.DT}",
                         value=imp[0, 0], reference=ref, rel_error=(imp[0, 0] - ref) / ref))
    # 3) straight up, no drag: apogee must match the rocket equation (should improve ~2x per halving)
    X = nominal_inputs(); X[0, 6] = 90.0; X[0, 2] = 0.0
    ref = vertical_vacuum_apogee()
    for dt in (0.02, 0.01, 0.005, 0.0025):
        a = simulate(X, dt=dt, drag=False, wind=False)[1][0]
        rows.append(dict(check="vacuum vertical apogee", case=f"dt={dt}", value=a, reference=ref,
                         rel_error=(a - ref) / ref))
    # 4) halve dt and see how much the impacts and the CEP move
    #    (separate random stream, not one of the study pools)
    for s in (1.0, 4.0):
        Xs = sample(2000, s, np.random.default_rng([C.BASE_SEED, 999, int(10 * s)]))
        imps, ceps = {}, {}
        for dt in (0.02, 0.01, 0.005, 0.0025):
            t0 = time.perf_counter()
            imps[dt] = simulate(Xs, dt=dt)[0] - nominal_impact(dt)
            ceps[dt] = np.median(np.hypot(*imps[dt].T))
        for dt in (0.02, 0.01, 0.005):
            d = np.sqrt(np.mean(np.sum((imps[dt] - imps[dt / 2]) ** 2, 1)))
            rows.append(dict(check="dt halving: RMS impact change", case=f"s={s:g}, dt={dt} vs {dt/2}",
                             value=d, reference=ceps[0.0025], rel_error=d / ceps[0.0025]))
            rows.append(dict(check="dt halving: CEP change", case=f"s={s:g}, dt={dt} vs {dt/2}",
                             value=ceps[dt] - ceps[dt / 2], reference=ceps[0.0025],
                             rel_error=(ceps[dt] - ceps[dt / 2]) / ceps[0.0025]))
    df = pd.DataFrame(rows)
    df["mlflow_run_id"] = run.info.run_id
    C.RESULTS.mkdir(exist_ok=True)
    df.to_csv(C.RESULTS / "verification.csv", index=False)
    T.log_metrics({f"relerr_{i}": r for i, r in enumerate(df.rel_error)})
    print(df.to_string(index=False, float_format=lambda v: f"{v:.4g}"))
