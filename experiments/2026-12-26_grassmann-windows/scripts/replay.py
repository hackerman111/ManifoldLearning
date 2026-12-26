"""Revisit every additive pilot on the two earlier samples, including failures."""

import hashlib
import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor

from analyze import verify_basis, write_csv
from study import (
    CFG,
    ADP_multi_index,
    ADP_solver,
    config,
    jobs,
    np,
    reference,
    sample,
    select_basis,
    solve,
    target,
)


def replay(job):
    group, family, seed, noise, _ = job
    before = json.loads(target(job).read_text())
    x, y, truth = sample(family, seed, noise)
    if (
        hashlib.sha256(x.tobytes() + y.tobytes() + truth.tobytes()).hexdigest()
        != before["sha256"]
    ):
        raise ValueError(job)
    model = ADP_multi_index(
        truth.shape[1],
        config(job, before["method_seed"]),
        ADP_solver(solve, **CFG["solver"]),
    ).fit(x, y)
    np.testing.assert_allclose(model.basis_, before["basis"], rtol=0, atol=1e-10)
    pilots = [row["basis"] for row in model.trace_]
    for basis, old in zip(pilots, before["trace"], strict=True):
        verify_basis(basis, truth, old)
    best, scores = select_basis(x, y, pilots)
    result = reference.scores(best, truth)
    verify_basis(best, truth, result)
    return dict(
        group=group,
        seed=seed,
        grass_b3=before["b3"],
        refined_b3=before["secondary"]["b3"],
        old_step=before["selected"],
        new_step=int(np.argmin(scores)),
        **result,
    )


if __name__ == "__main__":
    batch = [
        job
        for group in ("holdout", "repeat")
        for job in jobs(group)
        if job[1] == "additive" and job[-1] == "grass"
    ]
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = list(pool.map(replay, batch))
    write_csv("replay.csv", rows)
    print(len(rows), "trajectories checked")
    for key in ("grass_b3", "refined_b3", "b3", "worst", "edr"):
        print(key, np.mean([r[key] for r in rows]), max(r[key] for r in rows))
        if key != "edr":
            print("severe", [r["seed"] for r in rows if r[key] >= CFG["severe_sine"]])
