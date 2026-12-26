"""One additional candidate for the existing pooled Grassmann correction."""

import json
import multiprocessing
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

from single import (
    CFG,
    HERE,
    OUT,
    data_hash,
    dataset,
    grass,
    method_seed,
    normalized,
    np,
    reference,
    sample,
    select_basis,
    write,
)

SPEC = json.loads((HERE / "residual.json").read_text())


def rescue(x, y, basis):
    """Use a pooled basis. Return the winning basis and both training MSEs."""
    from pooled import _fit_link, _standardize

    z = _standardize(x)
    residual, gradient = _fit_link(z @ basis, y)
    keep = basis @ np.linalg.eigh(gradient.T @ gradient)[1][:, 1:]
    u = z - (z @ keep) @ keep.T
    direction = np.linalg.svd(u.T @ (residual[:, None] * u))[0][:, 0]
    candidate = np.column_stack((keep, direction))
    corrected, errors = select_basis(x, y, [candidate])
    previous = float(np.mean(residual**2))
    return (corrected if errors[0] < previous else basis), (previous, errors[0])


def inputs(scheme, seed):
    if scheme == "independent":
        return sample(scheme, SPEC["frequency"], seed)
    if scheme != "single":
        raise ValueError(scheme)
    u, y, truth = dataset(SPEC["frequency"], seed)
    return normalized(u), y, truth


def run(job):
    scheme, seed = job
    x, y, truth = inputs(scheme, seed)
    ms = method_seed(seed)
    t0 = time.perf_counter()
    b, pilots, i, stops = grass(x, y, ms)
    t1 = time.perf_counter()
    pooled, _ = select_basis(x, y, pilots)
    t2 = time.perf_counter()
    result, errors = rescue(x, y, pooled)
    t3 = time.perf_counter()
    m, info = reference.meanmave(x, y, ms, CFG["m"])
    if info["warnings"]:
        raise RuntimeError(info["warnings"])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    record = {
        "scheme": scheme,
        "seed": seed,
        "sha256": data_hash(x, y, truth),
        "errors": errors,
        "stops": stops,
        "fits": {},
    }
    for arm, q, seconds in [
        ("grass", b, t1 - t0),
        ("pool", pooled, t2 - t0),
        ("rescue", result, t3 - t0),
        ("mave", m, info["seconds"]),
    ]:
        record["fits"][arm] = {
            "basis": q.tolist(),
            "seconds": seconds,
            "rss_mib": info["rss_kib"] / 1024 if arm == "mave" else rss,
            "status": info["stop"] if arm == "mave" else stops[i],
            **reference.scores(q, truth),
        }
    path = OUT / "raw" / "residual" / f"{scheme}-{seed}.json"
    path.write_text(json.dumps(record, allow_nan=False))
    return path


def audit(path):
    raw = json.loads(path.read_text())
    scheme, seed = raw["scheme"], raw["seed"]
    x, y, truth = inputs(scheme, seed)
    assert raw["sha256"] == data_hash(x, y, truth)
    fits = raw["fits"]
    assert set(fits) == {"grass", "pool", "rescue", "mave"}
    q, errors = rescue(x, y, np.asarray(fits["pool"]["basis"]))
    np.testing.assert_allclose(q, fits["rescue"]["basis"], rtol=0, atol=1e-10)
    np.testing.assert_allclose(errors, raw["errors"], rtol=0, atol=1e-10)
    for arm, item in fits.items():
        b = np.asarray(item.pop("basis"))
        np.testing.assert_allclose(b.T @ b, np.eye(CFG["m"]), rtol=0, atol=1e-10)
        r = truth - b @ (b.T @ truth)
        values = [
            np.linalg.norm(r) / np.sqrt(CFG["m"]),
            np.linalg.norm(r, ord=2),
            *np.linalg.norm(r, axis=0),
        ]
        np.testing.assert_allclose(
            [item[k] for k in ("edr", "worst", "b1", "b2", "b3")],
            values,
            rtol=0,
            atol=1e-10,
        )
        yield {
            "scheme": scheme,
            "seed": seed,
            "arm": arm,
            **item,
            "pool_mse": errors[0],
            "candidate_mse": errors[1],
        }


if __name__ == "__main__":
    env = reference.prepare()
    env.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "-s"], cwd=HERE)),
    )
    folder = OUT / "raw" / "residual"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "environment.json").write_text(json.dumps(env, indent=2))
    jobs = [
        (s, SPEC["first_seed"] + i)
        for s in SPEC["designs"]
        for i in range(SPEC["replicates"])
    ]
    rows = []
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, path in enumerate(pool.map(run, jobs), 1):
            rows.extend(audit(path))
            print(i, len(jobs), path.name, flush=True)
    assert len({(r["scheme"], r["seed"], r["arm"]) for r in rows}) == 4 * len(jobs)
    write("residual.csv", rows)
