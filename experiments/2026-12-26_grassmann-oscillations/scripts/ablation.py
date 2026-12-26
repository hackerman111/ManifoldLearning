"""Retrospective controls for the role of the pilot and frequency search."""

import json
import multiprocessing
import time
from concurrent.futures import ProcessPoolExecutor

from audit import write
from run_osc import (
    CFG,
    data_hash,
    fit_harmonics,
    jobs,
    method_seed,
    np,
    reference,
    refit,
    sample,
    target,
)


def run(job):
    scheme, a, seed, _ = job
    x, y, truth = sample(scheme, a, seed)
    data = json.loads(target(job, "test").read_text())
    assert data["sha256"] == data_hash(x, y, truth)
    local = scheme == "clustered"
    prefix = "local_" if local else ""
    n = CFG["pilot_size"] if local else len(y)
    scale = CFG["pilot_scale"] if local else 1.0
    z = (x[:n] - x[:n].mean(axis=0)) / scale if local else x
    b = np.asarray(data["fits"][prefix + "pool"]["basis"])
    random = np.random.default_rng(method_seed(seed))
    q = np.linalg.qr(random.normal(size=b.shape))[0]
    rows = []
    for arm in ("direct", "random_pilot"):
        t0 = time.perf_counter()
        if arm == "direct":
            fit = refit(z, y[:n], b)
        else:
            fit, _, _ = fit_harmonics(z, y[:n], q, seed=CFG["harmonic_stream"])
        first = fit.status
        if local:
            fit = refit(x, y, fit.waves / scale)
        if arm == "direct" and data["fits"][prefix + "harmonic"]["which"] == "direct":
            main = data["fits"]["staged" if local else "harmonic"]
            np.testing.assert_allclose(fit.basis, main["basis"], rtol=0, atol=1.0e-8)
        row = {
            "scheme": scheme,
            "a": a,
            "seed": seed,
            "arm": arm,
            "initial_status": first,
            "final_status": fit.status,
            "refinement_seconds": time.perf_counter() - t0,
            **reference.scores(fit.basis, truth),
        }
        rows.append(row)
    return rows


if __name__ == "__main__":
    batch = [job for job in jobs("test") if job[3] == "python"]
    rows = []
    with ProcessPoolExecutor(
        max_workers=6, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, pair in enumerate(pool.map(run, batch), 1):
            rows.extend(pair)
            if i % 15 == 0:
                print(i, len(batch), flush=True)
    write("ablation.csv", rows)
