"""Fresh test of the frozen multi-scale design. All methods use the same pairs."""

import argparse
import json
import multiprocessing
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

from multiscale import SPEC, design_points, estimate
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


def dataset(family, seed):
    from design import link_signal

    a = 8 if family == "shifted" else family
    x, y, truth = sample("independent", a, seed)
    anchor = np.random.default_rng([seed, CFG["anchor_stream"]]).normal(size=CFG["d"])
    points = design_points(x, anchor)

    def normalize(v):
        return (v - v.mean()) / v.std()

    def old(z):
        return link_signal("oscillatory-frequency3", z, frequency=a)

    noise = y - normalize(old(x @ truth))
    z = points @ truth
    f = old(z)
    if family == "shifted":
        f = (
            0.8 * np.cos(5.5 * z[:, 0] + 0.3)
            + 0.65 * np.sin(9 * z[:, 1] - 0.4)
            + np.sin(10.5 * z[:, 2] + 0.5)
        )
    return points, normalize(f) + noise, truth


def path(family, seed):
    return OUT / "raw" / "scales" / f"{family}-{seed}.json"


def run(job):
    family, seed = job
    x, y, truth = dataset(family, seed)
    ms = method_seed(seed)
    t0 = time.perf_counter()
    b, pilots, i, stops = grass(x, y, ms)
    ts = time.perf_counter() - t0
    q, _ = select_basis(x, y, pilots)
    tq = time.perf_counter() - t0
    fitted, full, meta = estimate(x, y, seed=seed)
    mave, info = reference.meanmave(x, y, ms, CFG["m"])
    if info["warnings"]:
        raise RuntimeError(info["warnings"])
    out = {
        "family": family,
        "seed": seed,
        "sha256": data_hash(x, y, truth),
        "meta": meta,
        "grass_status": stops[i],
        "mave_status": info["stop"],
        "rss_mib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
        "mave_rss_mib": info["rss_kib"] / 1024,
        "fits": {},
    }
    for arm, basis, elapsed in [
        ("grass", b, ts),
        ("pool", q, tq),
        ("path", fitted.basis, meta["path_seconds"]),
        ("search", full.basis, meta["total_seconds"]),
        ("mave", mave, info["seconds"]),
    ]:
        row = {
            "basis": basis.tolist(),
            "seconds": elapsed,
            **reference.scores(basis, truth),
        }
        if arm in ("path", "search"):
            fit = fitted if arm == "path" else full
            row.update(waves=fit.waves.tolist(), mse=fit.mse, status=fit.status)
        out["fits"][arm] = row
    path(*job).write_text(json.dumps(out, allow_nan=False))
    return job


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    env = reference.prepare()
    env.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "-s"], cwd=HERE)),
    )
    folder = OUT / "raw" / "scales"
    folder.mkdir(exist_ok=True, parents=True)
    if args.smoke:
        print(run((8, 0)))
    else:
        (folder / "environment.json").write_text(json.dumps(env, indent=2))
        jobs = [
            (family, SPEC["first_seed"] + i)
            for family in SPEC["families"]
            for i in range(SPEC["replicates"])
        ]
        with ProcessPoolExecutor(
            max_workers=8, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for i, job in enumerate(pool.map(run, jobs), 1):
                print(i, len(jobs), job, flush=True)
