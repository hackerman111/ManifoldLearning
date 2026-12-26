"""Paired CPU benchmark. Archived generator and R MEANMAVE, separate designs."""
# ruff: noqa: E402

import argparse
import hashlib
import json
import multiprocessing
import os
import resource
import subprocess
import sys
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

for variable in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[variable] = "1"

import numpy as np
from harmonic import clustered_points, fit_harmonics, refit

HERE = Path(__file__).resolve().parents[1]
OUT = HERE / "outputs"
CFG = json.loads((HERE / "config.json").read_text())
sys.path.insert(0, str(HERE.parent / CFG["grassmann_protocol"] / "scripts"))
from study import (
    CFG as GRASS,
    ADP_multi_index,
    ADP_solver,
    config,
    reference,
    select_basis,
    solve,
)

reference.SRC = OUT / "source"
sys.path.insert(0, str(reference.SRC))


def jobs(split):
    for scheme in ("independent", "clustered"):
        for freq in reversed(CFG[scheme]):
            size = CFG["replicates_at_8"] if freq == 8 else CFG["replicates"]
            seeds = (
                [0, 1]
                if split == "smoke"
                else range(CFG["first_seed"], CFG["first_seed"] + size)
            )
            for seed in seeds:
                for method in ("python", "mave"):
                    yield scheme, freq, seed, method


def target(job, split):
    scheme, freq, seed, method = job
    return OUT / "raw" / split / f"{scheme}-{freq:g}-{seed}-{method}.json"


def sample(scheme, freq, seed):
    from design import catalog, generate, link_signal

    template = next(c for c in catalog("oscillation-seven") if c.frequency == 8)
    case = replace(template, n=CFG["n"], d=CFG["d"], noise=CFG["noise"], frequency=freq)
    x, y, truth = generate(case, seed)
    if freq == 8:
        original = next(
            c for c in catalog("seven-families") if c.name == "family-oscillatory"
        )
        for a, b in zip(
            (x, y, truth),
            generate(replace(original, n=case.n, d=case.d, noise=case.noise), seed),
            strict=True,
        ):
            np.testing.assert_array_equal(a, b)
    if scheme == "clustered":
        anchor = np.random.default_rng([seed, CFG["anchor_stream"]]).normal(size=case.d)
        local = clustered_points(x, anchor, CFG["pilot_size"], CFG["pilot_scale"])

        def signal(points):
            raw = link_signal(case.link, points @ truth, frequency=freq)
            return (raw - raw.mean()) / raw.std()

        # Reuse the same noise realization, obtain fresh responses at changed inputs.
        y = signal(local) + (y - signal(x))
        x = local
    return x, y, truth


def data_hash(x, y, truth):
    return hashlib.sha256(x.tobytes() + y.tobytes() + truth.tobytes()).hexdigest()


def method_seed(seed):
    return int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]) % (2**31 - 1)


def grass(x, y, ms):
    job = ("path", "oscillatory", 0, CFG["noise"], "grass")
    cfg = replace(config(job, ms), N_J=int(GRASS["center_fraction"] * len(y)))
    model = ADP_multi_index(CFG["m"], cfg, ADP_solver(solve, **GRASS["solver"])).fit(
        x, y
    )
    pilots = np.array([s["basis"] for s in model.trace_])
    selected = model.effective_parameters_["selected_iteration"]
    return (
        model.basis_,
        pilots,
        selected,
        [s["solver"]["stop_reason"] for s in model.trace_],
    )


def python_fits(x, y, ms, clustered):
    fits = {}

    def stage(u, v, prefix):
        start = time.perf_counter()
        b, pilots, selected, stops = grass(u, v, ms)
        fits[prefix + "grass"] = {
            "basis": b,
            "seconds": time.perf_counter() - start,
            "selected": selected,
            "stops": stops,
            "pilots": pilots.tolist(),
        }
        b, scores = select_basis(u, v, pilots)
        fits[prefix + "pool"] = {
            "basis": b,
            "seconds": time.perf_counter() - start,
            "selected": int(np.argmin(scores)),
            "scores": scores,
        }
        out, which, statuses = fit_harmonics(u, v, b, seed=CFG["harmonic_stream"])
        fits[prefix + "harmonic"] = {
            "basis": out.basis,
            "seconds": time.perf_counter() - start,
            "waves": out.waves.tolist(),
            "mse": out.mse,
            "which": which,
            "statuses": statuses,
            "final": out.status,
            "iterations": out.iterations,
        }
        return out.waves

    stage(x, y, "")
    if clustered:
        n, scale = CFG["pilot_size"], CFG["pilot_scale"]
        origin = x[:n].mean(axis=0)
        waves = stage((x[:n] - origin) / scale, y[:n], "local_")
        t0 = time.perf_counter()
        out = refit(x, y, waves / scale)
        fits["staged"] = {
            "basis": out.basis,
            "seconds": fits["local_harmonic"]["seconds"] + time.perf_counter() - t0,
            "waves": out.waves.tolist(),
            "mse": out.mse,
            "final": out.status,
            "iterations": out.iterations,
        }
    return fits


def run_job(job, split):
    scheme, freq, seed, method = job
    path = target(job, split)
    record = {"scheme": scheme, "freq": freq, "seed": seed, "method": method}
    try:
        x, y, truth = sample(scheme, freq, seed)
        ms = method_seed(seed)
        if method == "mave":
            b, meta = reference.meanmave(x, y, ms, CFG["m"])
            if meta["warnings"]:
                raise RuntimeError(meta["warnings"])
            fits = {"mave": dict(basis=b, **meta)}
        else:
            fits = python_fits(x, y, ms, scheme == "clustered")
        for fit in fits.values():
            basis = fit["basis"]
            fit.update(reference.scores(basis, truth))
            fit["basis"] = basis.tolist()
            fit.setdefault(
                "rss_kib", resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
            )
        record.update(
            sha256=data_hash(x, y, truth), method_seed=ms, fits=fits, status="ok"
        )
        json.dumps(record, allow_nan=False)
    except Exception:
        record = {"job": job, "status": "error", "error": traceback.format_exc()}
    path.with_suffix(".tmp").write_text(json.dumps(record, allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    return path.name, record.get("error")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("split", choices=("smoke", "test"))
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if reference.CFG["design"] != CFG["archive"]:
        raise ValueError("Archived version mismatch")
    env = reference.prepare()
    raw = OUT / "raw" / args.split
    raw.mkdir(parents=True, exist_ok=True)
    env.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], cwd=HERE, text=True
        ).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "-s"], cwd=HERE)),
        workers=args.workers,
    )
    (raw / "environment.json").write_text(json.dumps(env, indent=2))
    print(env, flush=True)
    batch = list(jobs(args.split))
    if args.split == "smoke":
        batch = [job for job in batch if job[1] in (8, 2) and job[2] == 0]
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(run_job, job, args.split) for job in batch]
        errors = 0
        for i, future in enumerate(as_completed(futures), 1):
            name, error = future.result()
            errors += int(error is not None)
            print(f"{i}/{len(batch)}", name, error or "ok", flush=True)
    sys.exit(bool(errors))


if __name__ == "__main__":
    main()
