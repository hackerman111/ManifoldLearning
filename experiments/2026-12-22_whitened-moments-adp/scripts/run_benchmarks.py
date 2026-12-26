"""Paired benchmarks for integrated whitened moments, AO, Grassmann, and Gaussian refinement."""

from __future__ import annotations

import glob
import json
import os
import sys
import time
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor, as_completed
from dataclasses import replace
from pathlib import Path
from statistics import median
from typing import Any

for _env_key in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[_env_key] = "1"

import numpy as np  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent.parent
ROOT = EXP_DIR.parent.parent
WEAK_DIR = ROOT / "experiments" / "2026-12-12_grassmann-weak"
CV_DIR = ROOT / "experiments" / "2026-12-15_adp-grassmann-control-variate"
SRC_DIR = WEAK_DIR / "outputs" / "source"
sys.path[:0] = [str(ROOT), str(SRC_DIR)]

from ADP import (  # noqa: E402
    ADP_Config,
    ADP_multi_index,
    ADP_solver,
    WhitenedMomentsConfig,
    refine_gaussian,
)
from ADP.engine.common.gaussian_refine import subspace_distance_fast  # noqa: E402
from ADP.solver.ao import solve as solve_ao  # noqa: E402
from ADP.solver.grassman import solve as solve_grassman  # noqa: E402
from design import catalog, generate, metrics  # noqa: E402


def _sample_tex_family(
    family: str, seed: int, n: int = 2000, d: int = 20
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    rng = np.random.default_rng(seed)
    B = np.linalg.qr(rng.standard_normal((d, 3)), mode="reduced")[0]
    X = rng.standard_normal((n, d))
    a, b, c = (X @ B).T
    f = {
        "additive": np.sin(a) + 0.5 * b**2 + 0.35 * np.tanh(c),
        "quadratic": a * a + 0.8 * b * b + 0.6 * c * c + 0.5 * a * b + 0.4 * b * c,
        "multiplicative": a * b * c,
        "saturating": np.tanh(2 * a) + np.tanh(2 * b) * np.tanh(2 * c),
        "localized": np.exp(-0.5 * (a * a + 2 * b * b + 3 * c * c)),
        "nondif": np.maximum(0.0, X @ B).sum(axis=1),
    }[family]
    y = (f - f.mean()) / f.std() + 0.3 * rng.standard_normal(n)
    return X, y, B


def _worst_sin(Q: np.ndarray, B: np.ndarray) -> float:
    return float(np.linalg.norm(B - Q @ (Q.T @ B), ord=2))


def _run_tex_job(task: tuple[str, int, str]) -> dict[str, Any]:
    family, seed, arm = task
    X, y, B = _sample_tex_family(family, seed, n=2000, d=20)
    base_kw: dict[str, Any] = {
        "seed": seed + 1_000_000,
        "N_loc": 10,
        "N_lin": 40,
        "N_J": 500,
        "N_phi": 10,
        "lambda_penalty": 0.05,
        "local_ridge": 1e-8,
        "h_min": 1.0,
        "select_step": "last",
        "estimator": "new",
    }
    if arm == "adp_ao":
        cfg = ADP_Config(**base_kw)
        solver = ADP_solver(solve_ao, max_steps=5)
    elif arm == "adp_grass":
        cfg = ADP_Config(**base_kw)
        solver = ADP_solver(solve_grassman, max_steps=20, tol=1e-6)
    elif arm == "white_ao":
        cfg = ADP_Config(**base_kw, whitened_moments=WhitenedMomentsConfig())
        solver = ADP_solver(solve_ao, max_steps=5)
    elif arm == "white_grass":
        cfg = ADP_Config(**base_kw, whitened_moments=WhitenedMomentsConfig())
        solver = ADP_solver(solve_grassman, max_steps=20, tol=1e-6)
    else:
        raise ValueError(f"Unknown arm: {arm}")

    t0 = time.perf_counter()
    model = ADP_multi_index(3, cfg, solver=solver).fit(X, y)
    sec = time.perf_counter() - t0
    Q = model.basis_

    t1 = time.perf_counter()
    Qg = refine_gaussian(X, y, Q, seed=seed + 2_000_000, rtol=1e-12)
    sec_g = time.perf_counter() - t1

    return {
        "family": family,
        "seed": seed,
        "arm": arm,
        "D": subspace_distance_fast(Q, B),
        "W": _worst_sin(Q, B),
        "D_gauss": subspace_distance_fast(Qg, B),
        "W_gauss": _worst_sin(Qg, B),
        "steps": len(model.trace_),
        "sec": sec,
        "sec_gauss": sec_g,
    }


def _run_seven_job(task: tuple[str, int, str]) -> dict[str, Any]:
    fam_name, seed, arm = task
    weak_cfg = json.loads((WEAK_DIR / "config.json").read_text(encoding="utf-8"))
    spec = weak_cfg["sets"]["test"]
    items = {
        item.name.removeprefix("family-"): item for item in catalog("seven-families")
    }
    case = replace(items[fam_name], n=spec["n"], d=spec["d"], noise=spec["noise"][0])
    x, y, truth = generate(case, seed)

    method_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]) % (
        2**31 - 1
    )
    adp_kw = dict(weak_cfg["adp"])
    if arm.endswith("_last"):
        adp_kw["select_step"] = "last"
    else:
        adp_kw["select_step"] = "best"

    cfg = ADP_Config(
        seed=method_seed,
        N_J=int(case.n * weak_cfg["center_fraction"]),
        N_lin=case.d * weak_cfg["N_lin_over_d"],
        whitened_moments=WhitenedMomentsConfig(),
        **adp_kw,
    )
    if arm.startswith("white_ao"):
        solver = ADP_solver(solve_ao, max_steps=5)
    else:
        solver = ADP_solver(solve_grassman, **weak_cfg["solver"])

    t0 = time.perf_counter()
    model = ADP_multi_index(case.m, cfg, solver=solver).fit(x, y)
    elapsed = time.perf_counter() - t0
    basis = model.basis_

    t1 = time.perf_counter()
    basis_g = refine_gaussian(x, y, basis, seed=seed + 2_000_000, rtol=1e-12)
    elapsed_g = time.perf_counter() - t1

    vals = metrics(basis, truth)
    vals_g = metrics(basis_g, truth)
    edr_ok = min(metrics(t["basis"], truth)["projector_distance"] for t in model.trace_)
    return {
        "family": fam_name,
        "seed": seed,
        "arm": arm,
        "edr": float(vals["projector_distance"]),
        "edr_ok": float(edr_ok),
        "worst": float(vals["max_sin_angle"]),
        "edr_gauss": float(vals_g["projector_distance"]),
        "worst_gauss": float(vals_g["max_sin_angle"]),
        "seconds": elapsed,
        "seconds_gauss": elapsed_g,
    }


def main() -> None:
    cfg = json.loads((EXP_DIR / "config.json").read_text(encoding="utf-8"))
    out_dir = EXP_DIR / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    workers = min(8, os.cpu_count() or 4)

    # --- Suite 1: ADP.tex 6-family paired benchmark ---
    tex_cfg = cfg["suite_adp_tex"]
    tex_tasks = [
        (fam, seed, arm)
        for seed in tex_cfg["seeds"]
        for fam in tex_cfg["families"]
        for arm in tex_cfg["arms"]
    ]
    t0 = time.perf_counter()
    tex_rows: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_run_tex_job, t) for t in tex_tasks]):
            tex_rows.append(fut.result())
    tex_elapsed = time.perf_counter() - t0
    print(f"=== Suite 1: ADP.tex 6-family (n=2000, d=20, m=3, J=500, 15 seeds) [{tex_elapsed:.1f}s] ===")
    print(f"{'Variant':18s} {'D<=0.1':>8s} {'Med D':>9s} {'Med W':>9s} {'Med sec':>9s}")
    tex_summary: dict[str, Any] = {}
    for arm in tex_cfg["arms"]:
        rows = [r for r in tex_rows if r["arm"] == arm]
        for refined in (False, True) if arm.startswith("white") else (False,):
            label = f"{arm}+G" if refined else arm
            dk = "D_gauss" if refined else "D"
            wk = "W_gauss" if refined else "W"
            ds = [r[dk] for r in rows]
            ws = [r[wk] for r in rows]
            ts = [r["sec"] + (r["sec_gauss"] if refined else 0.0) for r in rows]
            ok = sum(x <= 0.1 for x in ds)
            tex_summary[label] = {
                "ok": ok,
                "total": len(ds),
                "median_D": median(ds),
                "median_W": median(ws),
                "median_sec": median(ts),
                "by_family": {
                    fam: {
                        "median_D": median(r[dk] for r in rows if r["family"] == fam),
                        "median_W": median(r[wk] for r in rows if r["family"] == fam),
                        "ok": sum(r[dk] <= 0.1 for r in rows if r["family"] == fam),
                    }
                    for fam in tex_cfg["families"]
                },
            }
            print(
                f"{label:18s} {ok:3d}/{len(ds):<4d} {median(ds):9.4f} {median(ws):9.4f} {median(ts):9.3f}"
            )

    print("\nPer-family median D (Suite 1):")
    cols = ["adp_ao", "adp_grass", "white_ao", "white_ao+G", "white_grass", "white_grass+G"]
    print(f"{'Family':15s} " + " ".join(f"{c:>13s}" for c in cols))
    for fam in tex_cfg["families"]:
        vals = [tex_summary[c]["by_family"][fam]["median_D"] for c in cols]
        print(f"{fam:15s} " + " ".join(f"{v:13.4f}" for v in vals))

    # --- Suite 2: Repository 7-families (grassmann-weak test set) ---
    weak_cfg = json.loads((WEAK_DIR / "config.json").read_text(encoding="utf-8"))
    seeds7 = list(weak_cfg["sets"]["test"]["seeds"])
    families7 = [c.name.removeprefix("family-") for c in catalog("seven-families")]
    arms7 = cfg["suite_seven_families"]["arms"]
    tasks7 = [(fam, s, arm) for arm in arms7 for fam in families7 for s in seeds7]

    t1 = time.perf_counter()
    rows7: list[dict[str, Any]] = []
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for fut in as_completed([pool.submit(_run_seven_job, t) for t in tasks7]):
            rows7.append(fut.result())
    elapsed7 = time.perf_counter() - t1

    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for p in glob.glob(str(WEAK_DIR / "outputs" / "raw" / "test" / "*.json")):
        d = json.loads(Path(p).read_text(encoding="utf-8"))
        if d.get("status") == "ok":
            edr_ok = min(t["edr"] for t in d["trace"]) if "trace" in d else d["edr"]
            grouped[(d["family"], d["arm"])].append(
                {
                    "edr": d["edr"],
                    "edr_ok": edr_ok,
                    "worst": d["worst"],
                    "seconds": d["seconds"],
                }
            )
    cv_path = CV_DIR / "outputs" / "seven_families.json"
    if cv_path.exists():
        for r in json.loads(cv_path.read_text(encoding="utf-8")).get("rows", []):
            grouped[(r["family"], "grass_cv")].append(r)
    for r in rows7:
        grouped[(r["family"], r["arm"])].append(r)
        grouped[(r["family"], f"{r['arm']}+G")].append(
            {
                "edr": r["edr_gauss"],
                "edr_ok": r["edr_gauss"],
                "worst": r["worst_gauss"],
                "seconds": r["seconds"] + r["seconds_gauss"],
            }
        )

    arms_show = [
        "grass",
        "grass_cv",
        "mave",
        "white_ao_last",
        "white_ao_last+G",
        "white_grass_best",
        "white_grass_last",
        "white_grass_last+G",
    ]
    print(f"\n=== Suite 2: Repo 7-families test set (n=1000, d=25, m=3, 10 seeds) [{elapsed7:.1f}s] ===")
    hdr = f"{'Family':14s} | " + " | ".join(f"{a:18s}" for a in arms_show)
    print(hdr)
    print("-" * len(hdr))
    summary7: dict[str, dict[str, Any]] = {}
    for fam in families7:
        summary7[fam] = {}
        parts = []
        for a in arms_show:
            rs = grouped[(fam, a)]
            if rs:
                e = float(np.mean([r["edr"] for r in rs]))
                w = float(np.mean([r["worst"] for r in rs]))
                sec_m = float(np.mean([r["seconds"] for r in rs]))
                summary7[fam][a] = {"edr": e, "worst": w, "seconds": sec_m, "n": len(rs)}
                parts.append(f"{e:.3f} ({w:.3f})")
            else:
                parts.append("       ---        ")
        print(f"{fam:14s} | " + " | ".join(f"{p:18s}" for p in parts))

    non_osc = [f for f in families7 if f != "oscillatory"]
    for label, flist in (("Mean (6 non-o)", non_osc), ("Mean (all 7)", families7)):
        parts = []
        for a in arms_show:
            es = [summary7[f][a]["edr"] for f in flist if a in summary7[f]]
            ws = [summary7[f][a]["worst"] for f in flist if a in summary7[f]]
            parts.append(f"{np.mean(es):.3f} ({np.mean(ws):.3f})" if es else "---")
        print("-" * len(hdr))
        print(f"{label:14s} | " + " | ".join(f"{p:18s}" for p in parts))

    payload = {
        "suite_adp_tex": {
            "elapsed_seconds": tex_elapsed,
            "summary": tex_summary,
            "rows": tex_rows,
        },
        "suite_seven_families": {
            "elapsed_seconds": elapsed7,
            "summary": summary7,
            "rows": rows7,
        },
    }
    (out_dir / "results.json").write_text(
        json.dumps(payload, indent=2), encoding="utf-8"
    )
    print(f"\nSaved full results to {out_dir / 'results.json'}")


if __name__ == "__main__":
    main()
