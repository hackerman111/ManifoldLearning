"""Frozen comparisons. Each baseline sees the same points as its competitor."""
# ruff: noqa: E402

import argparse
import json
import multiprocessing
import os
import resource
import subprocess
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from pathlib import Path

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "outputs"
CFG = json.loads((HERE / "config.json").read_text())
sys.path.insert(0, str(HERE.parent / "2026-12-26_grassmann-oscillations" / "scripts"))
import active
import passive
from run_osc import data_hash, grass, method_seed, np, reference, sample, select_basis

reference.SRC = OUT / "source"
sys.path.insert(0, str(reference.SRC))


def signal(z, family):
    u, v, w = z.T
    if family.startswith("original"):
        a = float(family[8:])
        return np.sin(a * u) * np.cos(1.25 * a * v) + np.sin(1.5 * a * w)
    a = 8.0
    if family == "chirp":
        return (
            np.sin(a * (u + 0.3 * u**2))
            + 0.85 * np.sin(a * (v + 0.25 * v * w))
            + 0.75 * np.cos(a * (1.15 * w + 0.3 * u * v))
        )
    if family == "triangle":
        return (
            np.arcsin(np.sin(a * u))
            + 0.8 * np.arcsin(np.cos(a * v))
            + 0.75 * np.arcsin(np.sin(1.3 * a * w))
        )
    if family == "beat":
        return sum(np.sin(a * t) + np.sin((a + 1) * t) for t in (u, v, w))
    if family == "radial":
        return np.cos(a * np.sqrt(u * u + v * v + w * w))
    if family == "square":
        return sum(np.sign(np.sin(a * t)) for t in (u, v, w))
    if family == "mixed":
        return np.sin(0.3 * a * u) + 0.85 * np.sin(a * v) + 0.8 * np.cos(3 * a * w)
    if family == "phase":
        return np.cos(a * (u + 0.35 * np.sin(2 * v) + 0.4 * np.sin(2 * w)))
    if family in ("amplitude", "switch"):
        envelope = (
            1.6
            + 0.7 * np.cos(1.4 * u)
            + 0.7 * np.sin(1.4 * v)
            + 0.65 * np.cos(1.2 * w + 0.8)
        )
        phase = np.sin(a * (u + 0.35 * v * w))
        return envelope * (phase if family == "amplitude" else np.sign(phase))
    if family == "warped":
        return (
            np.sin(8 * u + 1.5 * np.sin(3 * v))
            + 0.85 * np.cos(8 * v + 1.4 * np.sin(w))
            + 0.7 * np.sin(8 * w + 1.1 * np.sin(u))
        )
    raise ValueError(family)


def dataset(family, seed):
    x, y, b = sample("independent", 8, seed)
    f = signal(x @ b, "original8")
    eps = y - (f - f.mean()) / f.std()
    g = signal(x @ b, family)
    center, scale = g.mean(), g.std()

    def response(points):
        return (signal(points @ b, family) - center) / scale

    if family.startswith("original"):
        xx, yy, bb = sample("independent", int(family[8:]), seed)
        np.testing.assert_array_equal(x, xx)
        np.testing.assert_array_equal(b, bb)
        np.testing.assert_allclose(response(x) + eps, yy, atol=1.0e-12, rtol=0)
        return x, yy, b, response, eps
    return x, response(x) + eps, b, response, eps


def acquire(response, noise, ms, mode):
    points, labels = [], []

    def measure(x):
        start = sum(map(len, points))
        y = response(x) + noise[start : start + len(x)]
        points.append(x.copy())
        labels.append(y.copy())
        return y

    q, info = active.estimate(measure, d=CFG["d"], m=CFG["m"], seed=ms, mode=mode)
    assert sum(map(len, points)) == info["measurements"] == CFG["n"]
    return np.vstack(points), np.concatenate(labels), q, info


def path(job):
    family, seed, design = job
    return OUT / "raw" / f"{family}-{seed}-{design}.json"


def run(job):
    family, seed, design = job
    x, y, b, response, noise = dataset(family, seed)
    ms = method_seed(seed)
    fits = {}
    meta = {}

    def add(arm, q, seconds, digest):
        fits[arm] = {
            "basis": q.tolist(),
            "seconds": seconds,
            "sha256": digest,
            **reference.scores(q, b),
        }

    if design == "active":
        for arm in ("fixed", "isotropic", "adaptive"):
            now = time.perf_counter()
            x, y, q, info = acquire(response, noise, ms, arm)
            elapsed = time.perf_counter() - now
            meta[arm] = info
            add(arm, q, elapsed, data_hash(x, y, b))
    digest = data_hash(x, y, b)
    now = time.perf_counter()
    base, pilots, i, stops = grass(x, y, ms)
    meta["grass"] = {"selected": i, "stops": stops}
    add("grass", base, time.perf_counter() - now, digest)
    q, scores = select_basis(x, y, pilots)
    meta["pool"] = {"scores": scores}
    add("pool", q, time.perf_counter() - now, digest)
    if design == "passive":
        ext, info = passive.estimate(x, y, q, seed=ms)
        meta["spectral"] = info
        add("spectral", ext, time.perf_counter() - now, digest)
    q, info = reference.meanmave(x, y, ms, CFG["m"])
    if info["warnings"]:
        raise RuntimeError(info["warnings"])
    add("mave", q, info["seconds"], digest)
    meta["mave_status"] = info["stop"]
    meta["mave_rss_mib"] = info["rss_kib"] / 1024
    meta["rss_mib"] = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
    result = {"job": job, "meta": meta, "fits": fits}
    path(job).write_text(json.dumps(result, allow_nan=False))
    return job


def jobs():
    for family in CFG["families"]:
        n = CFG["replicates_original"] if family == "original8" else CFG["replicates"]
        for i in range(n):
            for design in ("passive", "active"):
                yield family, CFG["first_seed"] + i, design


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if reference.CFG["design"] != CFG["archive"]:
        raise ValueError("Generator version mismatch")
    env = reference.prepare()
    env.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "-s"], cwd=HERE)),
        workers=args.workers,
    )
    (OUT / "raw").mkdir(exist_ok=True, parents=True)
    if not args.smoke:
        (OUT / "raw" / "environment.json").write_text(json.dumps(env, indent=2))
    batch = (
        [("original8", 1, k) for k in ("passive", "active")]
        if args.smoke
        else list(jobs())
    )
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(run, job) for job in batch]
        for i, completed in enumerate(as_completed(futures), 1):
            print(i, len(batch), *completed.result(), flush=True)
