"""Paired CPU fits. Read the original generator and MEANMAVE worker from local Git."""

# ruff: noqa: E402
import argparse
import csv
import hashlib
import importlib
import json
import os
import resource
import subprocess
import sys
import tempfile
import time
import traceback
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np
import scipy

HERE = Path(__file__).resolve().parents[1]
ROOT = HERE.parents[1]
OUT = HERE / "outputs"
SRC = OUT / "source"
CFG = json.loads((HERE / "config.json").read_text())
sys.path[:0] = [str(ROOT), str(SRC)]

from ADP.core.ADP_Config import ADP_Config
from ADP.core.ADP_Solver import ADP_solver
from ADP.core.multi.ADP_multi_index import ADP_multi_index
from ADP.solver.grassman import solve


def prepare():
    SRC.mkdir(exist_ok=True, parents=True)
    for name in ("design.py", "worker.R", "methods.R", "loo1_wls_study.py"):
        src = f"{CFG['design']}:benchmarks/experiments/r_sdr/{name}"
        if name == "loo1_wls_study.py":
            src = src.replace("/r_sdr/", "/")
        data = subprocess.check_output(["git", "show", src], cwd=ROOT)
        if not (SRC / name).exists() or (SRC / name).read_bytes() != data:
            (SRC / name).write_bytes(data)
    importlib.invalidate_caches()
    paths = subprocess.check_output(
        [
            "Rscript",
            "--no-init-file",
            "--no-save",
            "--no-restore",
            "-e",
            'cat(.libPaths(),sep="\\n")',
        ],
        text=True,
    ).splitlines()
    os.environ["R_LIBS_USER"] = os.pathsep.join(paths)
    r = subprocess.check_output(
        [
            "Rscript",
            "--vanilla",
            "-e",
            'cat(R.version.string,as.character(packageVersion("MAVE")))',
        ],
        text=True,
    )
    return {
        "python": sys.version.split()[0],
        "numpy": np.__version__,
        "scipy": scipy.__version__,
        "R_MAVE": r,
    }


def tasks(group, arms):
    from design import Case, catalog

    spec = CFG["sets"][group]
    items = catalog("seven-families")
    if group == "weak":
        items = [
            Case(f"family-{name}", spec["n"], spec["d"], 2, name)
            for name in spec["cases"]
        ]
    for seed in spec["seeds"]:
        for item in items:
            name = item.name.removeprefix("family-")
            if "cases" in spec and name not in spec["cases"]:
                continue
            for noise in spec["noise"]:
                case = replace(item, n=spec["n"], d=spec["d"], noise=noise)
                for arm in arms:
                    yield group, case, seed, arm


def target(job):
    group, case, seed, arm = job
    return OUT / "raw" / group / f"{case.name}-{seed}-{case.noise:g}-{arm}.json"


def meanmave(x, y, seed, m):
    with tempfile.TemporaryDirectory() as work:
        np.savetxt(Path(work) / "x", x, delimiter=",", fmt="%.17g")
        np.savetxt(Path(work) / "y", y, delimiter=",", fmt="%.17g")
        proc = subprocess.run(
            [
                "Rscript",
                "--vanilla",
                SRC / "worker.R",
                "MAVE-package",
                "x",
                "y",
                "basis",
                "meta",
                str(seed),
                str(m),
                "1",
                "1e-6",
            ],
            cwd=work,
            capture_output=True,
            text=True,
            timeout=300,
        )
        if proc.returncode:
            raise RuntimeError(proc.stderr)
        with (Path(work) / "meta").open() as meta:
            row = next(csv.DictReader(meta, delimiter="\t"))
        basis = np.loadtxt(Path(work) / "basis", delimiter=",")
        return basis, {
            "seconds": float(row["fit_seconds"]),
            "stop": row["stop_reason"],
            "rss_kib": resource.getrusage(resource.RUSAGE_CHILDREN).ru_maxrss,
            "warnings": proc.stderr.strip(),
        }


def original(x, y, config, solver, m=3):
    return ADP_multi_index(m, config=config, solver=solver).fit(x, y)


def scores(basis, truth):
    from design import metrics

    values = metrics(basis, truth)
    q = np.linalg.qr(basis)[0]
    axis = np.linalg.norm(truth - q @ (q.T @ truth), axis=0)
    return {
        "edr": values["projector_distance"],
        "worst": values["max_sin_angle"],
        "b1": float(axis[0]),
        "b2": float(axis[1]),
        "b3": float(axis[2]) if len(axis) == 3 else None,
    }


def data(group, case, seed):
    from design import generate

    if group == "weak":
        from loo1_wls_study import _generate_suite1_case

        return _generate_suite1_case(
            {"weak": "Weak(8,2)", "mixture": "Mixture(8,2)"}[case.link], seed
        )
    return generate(case, seed)


def fit(job, env):
    group, case, seed, arm = job
    path = target(job)
    path.parent.mkdir(parents=True, exist_ok=True)
    method_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]) % (
        2**31 - 1
    )
    x, y, truth = data(group, case, seed)
    digest = hashlib.sha256(x.tobytes() + y.tobytes() + truth.tobytes()).hexdigest()
    result = {
        "group": group,
        "family": case.name[7:],
        "noise": case.noise,
        "seed": seed,
        "method_seed": method_seed,
        "arm": arm,
        "sha256": digest,
        "env": env,
    }
    try:
        if arm == "mave":
            basis, meta = meanmave(x, y, method_seed, case.m)
        else:
            spec = CFG["sets"][group]
            options = CFG["solver"].copy()
            if "max_steps" in spec:
                options["max_steps"] = spec["max_steps"]
            config = ADP_Config(
                seed=method_seed,
                N_J=int(case.n * CFG["center_fraction"]),
                N_lin=case.d * CFG["N_lin_over_d"],
                **(CFG["adp"] | spec.get("override", {})),
            )
            solver = ADP_solver(solve, **options)
            fn = original if arm == "grass" else importlib.import_module(arm).fit
            start = time.perf_counter()
            model = fn(x, y, config, solver, m=case.m)
            seconds = time.perf_counter() - start
            basis = model.basis_
            trace = [
                dict(
                    h=t["h"],
                    alpha=t["alpha"],
                    error=t["err"],
                    certified=bool(t["solver"]["converged"]),
                    inner_stop=t["solver"]["stop_reason"],
                    **scores(t["basis"], truth),
                )
                for t in model.trace_
            ]
            meta = {
                "seconds": seconds,
                "trace": trace,
                "stop": model.result_.stop_reason,
                "selected": int(model.effective_parameters_["selected_iteration"]),
                "rss_kib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                "certified": sum(step["certified"] for step in trace),
                "outer": len(trace),
            }
        result.update(status="ok", basis=basis.tolist(), **meta, **scores(basis, truth))
        json.dumps(result, allow_nan=False)
    except Exception:
        result.update(status="error", exception=traceback.format_exc())
    path.with_suffix(".tmp").write_text(json.dumps(result, allow_nan=False))
    path.with_suffix(".tmp").replace(path)
    return path.name, result.get("edr", result.get("exception"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("group", choices=CFG["sets"])
    parser.add_argument(
        "arms", nargs="*", choices=["grass", "mave", *CFG["candidates"]]
    )
    parser.add_argument("--jobs", type=int, default=6)
    args = parser.parse_args()
    env = prepare()
    default = CFG["candidates"] if args.group == "select" else [CFG["selected"]]
    arms = args.arms or ["grass", "mave", *default]
    if args.group != "select" and set(arms) - {"grass", "mave", CFG["selected"]}:
        parser.error("only selected variant and references may run after selection")
    jobs = list(tasks(args.group, arms))
    errors = 0
    with ProcessPoolExecutor(max_workers=args.jobs, max_tasks_per_child=1) as pool:
        futures = [pool.submit(fit, job, env) for job in jobs]
        for j, future in enumerate(as_completed(futures), 1):
            name, value = future.result()
            errors += isinstance(value, str)
            print(f"{j}/{len(jobs)}", name, value, flush=True)
    sys.exit(bool(errors))
