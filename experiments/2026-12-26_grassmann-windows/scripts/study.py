"""Run independent, paired CPU fits. Read the archived generators via local Git."""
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

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
OUT = HERE / "outputs"
CFG = json.loads((HERE / "config.json").read_text())
LEGACY = HERE.parent / CFG["profile"]
sys.path[:0] = [str(ROOT), str(LEGACY / "scripts")]
import run as reference
from pooled import refine, select_basis

from ADP import AdaptiveCentersConfig, ADP_Config, ADP_multi_index, ADP_solver
from ADP.solver.grassman import solve

reference.SRC = OUT / "source"
sys.path.insert(0, str(reference.SRC))


def jobs(group):
    spec = CFG["groups"][group]
    for offset in range(spec["count"]):
        for family in spec.get("families", CFG["seven"] + CFG["two"]):
            first = spec["first"]
            if family in CFG["two"]:
                first = spec.get("small_first", first)
            for noise in spec["noise"]:
                for arm in spec["arms"]:
                    yield group, family, first + offset, noise, arm


def target(job):
    group, family, seed, noise, arm = job
    return OUT / "raw" / group / f"{family}-{seed}-{noise:g}-{arm}.json"


def sample(family, seed, noise):
    if family in CFG["two"]:
        from loo1_wls_study import _generate_suite1_case

        if noise != 0.3:
            raise ValueError("The two-index generator has fixed noise")
        return _generate_suite1_case(family.capitalize() + "(8,2)", seed)
    from design import catalog, generate

    case = next(c for c in catalog("seven-families") if c.name == "family-" + family)
    return generate(
        replace(case, n=CFG["large"]["n"], d=CFG["large"]["d"], noise=noise), seed
    )


def config(job, method_seed):
    group, family, _, _, arm = job
    flags = CFG["arms"][arm]
    profile = CFG["small" if family in CFG["two"] else "large"]
    return ADP_Config(
        seed=method_seed,
        N_J=int(CFG["center_fraction"] * profile["n"]),
        N_lin=CFG["N_lin_over_d"] * profile["d"],
        N_loc=profile["N_loc"],
        N_phi=CFG["groups"][group].get("N_phi", profile["N_phi"]),
        h_min=profile["h_min"],
        direction_mode="localized" if "local" in flags else "auto",
        experimental_centers=AdaptiveCentersConfig(
            lambda_floor=CFG["lambda_floor"] if "floor" in flags else 0.0,
            relax_below_h=CFG["relax_below_h"] if "wide" in flags else 0.0,
        )
        if "floor" in flags or "wide" in flags
        else None,
        **CFG["adp"],
    )


def fit(job):
    group, family, seed, noise, arm = job
    path = target(job)
    result = {
        "group": group,
        "family": family,
        "seed": seed,
        "noise": noise,
        "arm": arm,
    }
    try:
        x, y, truth = sample(family, seed, noise)
        m = truth.shape[1]
        method_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]) % (
            2**31 - 1
        )
        result.update(
            method_seed=method_seed,
            sha256=hashlib.sha256(
                x.tobytes() + y.tobytes() + truth.tobytes()
            ).hexdigest(),
        )
        start = time.perf_counter()
        if arm == "mave":
            basis, meta = reference.meanmave(x, y, method_seed, m)
            result.update(**meta)
        else:
            model = ADP_multi_index(
                m, config(job, method_seed), ADP_solver(solve, **CFG["solver"])
            ).fit(x, y)
            basis = model.basis_
            result.update(
                seconds=time.perf_counter() - start,
                stop=model.result_.stop_reason,
                rss_kib=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                selected=model.effective_parameters_["selected_iteration"],
                n_phi=model.effective_parameters_["N_phi"],
                trace=[
                    dict(
                        h=r["h"],
                        alpha=r["alpha"],
                        mass_alpha=r.get("mass_alpha", r["alpha"]),
                        mass=r["mean_mass"],
                        err=r["err"],
                        converged=bool(r["solver"]["converged"]),
                        stop=r["solver"]["stop_reason"],
                        **reference.scores(r["basis"], truth),
                    )
                    for r in model.trace_
                ],
            )
        result.update(
            wall=time.perf_counter() - start,
            basis=basis.tolist(),
            **reference.scores(basis, truth),
        )
        if group in ("holdout", "repeat", "path") and arm != "mave":
            before = time.perf_counter()
            other = refine(x, y, basis)
            result["secondary"] = dict(
                seconds=time.perf_counter() - before,
                basis=other.tolist(),
                **reference.scores(other, truth),
            )
        if group == "path" and arm == "grass":
            bases = [r["basis"] for r in model.trace_]
            result["pilots"] = [b.tolist() for b in bases]
            for label, correct in (("select", False), ("select+pooled", True)):
                before = time.perf_counter()
                other, scores = select_basis(x, y, bases, correct=correct)
                result[label] = dict(
                    seconds=time.perf_counter() - before,
                    basis=other.tolist(),
                    scores=scores,
                    **reference.scores(other, truth),
                )
        result["status"] = "ok"
        json.dumps(result, allow_nan=False)
    except Exception:
        result.update(status="error", exception=traceback.format_exc())
    path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    return path.name, result.get("exception")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=CFG["groups"])
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()
    if reference.CFG["design"] != CFG["design"]:
        raise RuntimeError("Unexpected archived generator version")
    env = reference.prepare()
    raw = OUT / "raw" / args.group
    raw.mkdir(parents=True, exist_ok=True)
    env.update(
        commit=subprocess.check_output(
            ["git", "rev-parse", "HEAD"], text=True, cwd=ROOT
        ).strip(),
        dirty=bool(subprocess.check_output(["git", "status", "--short"], cwd=ROOT)),
        workers=args.workers,
    )
    (raw / "environment.json").write_text(json.dumps(env, indent=2))
    print(env, flush=True)
    failed = 0
    with ProcessPoolExecutor(
        max_workers=args.workers, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        futures = [pool.submit(fit, job) for job in jobs(args.group)]
        for idx, future in enumerate(as_completed(futures), 1):
            name, error = future.result()
            failed += int(error is not None)
            print(f"{idx}/{len(futures)}", name, error or "ok", flush=True)
    sys.exit(bool(failed))


if __name__ == "__main__":
    main()
