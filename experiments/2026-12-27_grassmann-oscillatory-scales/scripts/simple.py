"""Two minimal alternatives, fixed before running a separate set of seeds."""

import argparse
import json
import multiprocessing
import resource
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor

from bench import (
    CFG,
    HERE,
    OUT,
    acquire,
    active,
    data_hash,
    dataset,
    grass,
    method_seed,
    np,
    reference,
    select_basis,
)
from report import metrics, write

PLAN = json.loads((HERE / "simple.json").read_text())
DIR = OUT / "raw" / "simple"


def cloud(response, noise, ms):
    d = CFG["d"]
    rng = np.random.default_rng(ms)
    t = np.r_[0.0, np.geomspace(0.008, 1.35, 9)]
    u, v = rng.normal(size=(2, 10, 1, d))
    pilot = (u * np.cos(t)[None, :, None] + v * np.sin(t)[None, :, None]).reshape(-1, d)
    y0 = response(pilot) + noise[:100]
    freq = 0.78 / active.choose_radius(t, y0.reshape(10, 10))
    s = min(PLAN["max_radius"], PLAN["target_phase"] / freq)
    center = rng.normal(size=d) * np.sqrt(1 - s * s)
    x = center + s * rng.normal(size=(CFG["n"] - len(pilot), d))
    y = response(x) + noise[len(pilot) :]
    return (x - x.mean(0)) / s, y, s, pilot, y0


def inputs(job):
    family, seed, design = job
    x, y, truth, response, noise = dataset(family, seed)
    ms = method_seed(seed)
    radius = None
    other = None
    if design == "cloud":
        x, y, radius, pilot, y0 = cloud(response, noise, ms)
        assert len(y) + len(y0) == CFG["n"]
        t0 = time.perf_counter()
        xx, yy, q, info = acquire(response, noise, ms, "adaptive")
        elapsed = time.perf_counter() - t0
        np.testing.assert_array_equal(pilot, xx[:100])
        np.testing.assert_array_equal(y0, yy[:100])
        other = (q, info, elapsed, data_hash(xx, yy, truth))
    return x, y, truth, ms, radius, other


def run(job):
    family, seed, design = job
    x, y, truth, ms, radius, other = inputs(job)
    digest = data_hash(x, y, truth)
    fits = {}

    def add(arm, q, seconds, stop, checksum=digest, rss=None):
        fits[arm] = dict(
            basis=q.tolist(),
            seconds=seconds,
            stop=stop,
            sha256=checksum,
            rss_mib=rss
            if rss is not None
            else resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
            **reference.scores(q, truth),
        )

    if other is not None:
        q, info, elapsed, checksum = other
        add("adaptive", q, elapsed, info["trace"][-1]["stop"], checksum)
    targets = {"": y}
    if design == "passive":
        targets["abs_"] = np.abs(y - y.mean())
    for prefix, v in targets.items():
        now = time.perf_counter()
        b, pilots, i, stops = grass(x, v, ms)
        add(prefix + "grass", b, time.perf_counter() - now, stops[i])
        q, scores = select_basis(x, v, pilots)
        add(prefix + "pool", q, time.perf_counter() - now, stops[np.argmin(scores)])
    q, info = reference.meanmave(x, y, ms, CFG["m"])
    if info["warnings"]:
        raise RuntimeError(info["warnings"])
    add("mave", q, info["seconds"], info["stop"], rss=info["rss_kib"] / 1024)
    path = DIR / f"{family}-{seed}-{design}.json"
    path.write_text(
        json.dumps({"job": job, "radius": radius, "fits": fits}, allow_nan=False)
    )
    return path.name


def jobs():
    for design, families in (
        ("passive", PLAN["independent"]),
        ("cloud", CFG["families"]),
    ):
        for family in families:
            for i in range(PLAN["replicates"]):
                yield family, PLAN["first_seed"] + i, design


def audit():
    rows = []
    for job in jobs():
        family, seed, design = job
        record = json.loads((DIR / f"{family}-{seed}-{design}.json").read_text())
        x, y, b, _, s, other = inputs(job)
        assert tuple(record["job"]) == job and s == record["radius"]
        assert set(record["fits"]) == (
            {"grass", "pool", "mave"}
            | ({"adaptive"} if other else {"abs_grass", "abs_pool"})
        )
        for arm, item in record["fits"].items():
            q = np.array(item.pop("basis"))
            np.testing.assert_allclose(q.T @ q, np.eye(CFG["m"]), rtol=0, atol=1.0e-10)
            np.testing.assert_allclose(
                metrics(q, b),
                [item[k] for k in ("edr", "worst", "b1", "b2", "b3")],
                rtol=0,
                atol=1.0e-10,
            )
            digest = item.pop("sha256")
            if arm == "adaptive":
                assert digest == other[-1]
                np.testing.assert_array_equal(q, other[0])
            else:
                assert digest == data_hash(x, y, b)
            rows.append(
                dict(
                    family=family,
                    seed=seed,
                    design=design,
                    arm=arm,
                    cloud_radius=s,
                    **item,
                )
            )
    write("simple.csv", rows)
    print("Verified", len(rows), "fits on", len(list(jobs())), "jobs")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--workers", type=int, default=9)
    args = parser.parse_args()
    if not args.audit:
        env = reference.prepare()
        DIR.mkdir(exist_ok=True, parents=True)
        env.update(
            commit=subprocess.check_output(
                ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
            ).strip(),
            dirty=bool(subprocess.check_output(["git", "status", "-s"], cwd=HERE)),
            workers=args.workers,
        )
        (DIR / "environment.json").write_text(json.dumps(env, indent=2))
        with ProcessPoolExecutor(
            max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
        ) as pool:
            for i, name in enumerate(pool.map(run, jobs()), 1):
                print(i, name, flush=True)
    audit()
