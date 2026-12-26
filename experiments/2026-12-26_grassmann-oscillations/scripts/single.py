"""One local cloud. Keep the previous Grassmann pipeline and link fit intact."""

import json
import multiprocessing
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

from audit import write
from run_osc import (
    CFG,
    HERE,
    OUT,
    data_hash,
    grass,
    method_seed,
    np,
    reference,
    sample,
    select_basis,
)

PLAN = json.loads((HERE / "single.json").read_text())
SCALE = PLAN["scale"]


def points(independent, anchor):
    """Call before measuring responses. Draw the center independently of the rows."""
    return np.sqrt(1 - SCALE**2) * anchor + SCALE * independent


def normalized(x):
    return (x - x.mean(axis=0)) / SCALE


def dataset(a, seed):
    from design import link_signal

    x, y, truth = sample("independent", a, seed)
    center = np.random.default_rng([seed, CFG["anchor_stream"]]).normal(size=x.shape[1])
    u = points(x, center)

    def signal(design):
        f = link_signal("oscillatory-frequency3", design @ truth, frequency=a)
        return (f - f.mean()) / f.std()

    v = signal(u) + (y - signal(x))
    np.testing.assert_allclose(normalized(u), x - x.mean(axis=0), atol=1e-12, rtol=0)
    return u, v, truth


def run(job):
    a, seed = job
    u, y, truth = dataset(a, seed)
    x, ms = normalized(u), method_seed(seed)
    t0 = time.perf_counter()
    b, pilots, i, stops = grass(x, y, ms)
    t1 = time.perf_counter()
    q, scores = select_basis(x, y, pilots)
    t2 = time.perf_counter()
    m, info = reference.meanmave(x, y, ms, CFG["m"])
    if info["warnings"]:
        raise RuntimeError(info["warnings"])
    rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    record = {"a": a, "seed": seed, "sha256": data_hash(u, y, truth), "fits": {}}
    for arm, basis, seconds, memory, status in (
        ("grass", b, t1 - t0, rss, stops[i]),
        ("pool", q, t2 - t0, rss, stops[np.argmin(scores)]),
        ("mave", m, info["seconds"], info["rss_kib"] / 1024, info["stop"]),
    ):
        record["fits"][arm] = {
            "basis": basis.tolist(),
            "seconds": seconds,
            "rss_mib": memory,
            "status": status,
            **reference.scores(basis, truth),
        }
    path = OUT / "raw" / "single" / f"{a}-{seed}.json"
    path.write_text(json.dumps(record, allow_nan=False))
    return path


def verify(path):
    raw = json.loads(path.read_text())
    a, seed = raw["a"], raw["seed"]
    x, y, truth = dataset(a, seed)
    assert raw["sha256"] == data_hash(x, y, truth)
    assert set(raw["fits"]) == {"grass", "pool", "mave"}
    for arm, item in raw["fits"].items():
        b = np.array(item.pop("basis"))
        np.testing.assert_allclose(b.T @ b, np.eye(CFG["m"]), atol=1e-10, rtol=0)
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
        yield {"a": a, "seed": seed, "arm": arm, **item}


if __name__ == "__main__":
    env = reference.prepare()
    env.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "-s"], cwd=HERE)),
    )
    folder = OUT / "raw" / "single"
    folder.mkdir(exist_ok=True, parents=True)
    (folder / "environment.json").write_text(json.dumps(env, indent=2))
    jobs = [
        (a, PLAN["first_seed"] + i)
        for a in PLAN["frequencies"]
        for i in range(PLAN["replicates"])
    ]
    rows = []
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        for i, path in enumerate(pool.map(run, jobs), 1):
            rows.extend(verify(path))
            print(i, len(jobs), path.name, flush=True)
    assert len({(r["a"], r["seed"], r["arm"]) for r in rows}) == 3 * len(jobs)
    write("single.csv", rows)
