"""Compare ADP_Grassmann_CV against grass/mave/p1 on the 7-families (m=3) test set."""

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
from typing import Any

for name in (
    "OPENBLAS_NUM_THREADS",
    "OMP_NUM_THREADS",
    "MKL_NUM_THREADS",
    "BLIS_NUM_THREADS",
):
    os.environ[name] = "1"

import numpy as np

EXP_DIR = Path(__file__).resolve().parent.parent
ROOT = EXP_DIR.parent.parent
WEAK_DIR = ROOT / "experiments" / "2026-12-12_grassmann-weak"
SRC_DIR = WEAK_DIR / "outputs" / "source"
sys.path[:0] = [str(ROOT), str(SRC_DIR)]

from ADP.core.ADP_Config import ADP_Config  # noqa: E402
from ADP.core.ADP_Solver import ADP_solver  # noqa: E402
from ADP.core.control_variate import ControlVariateConfig  # noqa: E402
from ADP.core.multi.ADP_multi_index import ADP_multi_index  # noqa: E402
from ADP.solver.grassman import solve as solve_grassman  # noqa: E402
from design import catalog, generate, metrics  # noqa: E402


def _run_one(task: tuple[str, int]) -> dict[str, Any]:
    fam_name, seed = task
    weak_cfg = json.loads((WEAK_DIR / "config.json").read_text(encoding="utf-8"))
    exp_cfg = json.loads((EXP_DIR / "config.json").read_text(encoding="utf-8"))
    spec = weak_cfg["sets"]["test"]

    items = {item.name.removeprefix("family-"): item for item in catalog("seven-families")}
    case = replace(items[fam_name], n=spec["n"], d=spec["d"], noise=spec["noise"][0])
    x, y, truth = generate(case, seed)

    method_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]) % (
        2**31 - 1
    )
    cv_cfg = ControlVariateConfig(
        **{
            **exp_cfg["control_variate"],
            "ridge_grid": tuple(exp_cfg["control_variate"]["ridge_grid"]),
        }
    )
    config = ADP_Config(
        seed=method_seed,
        N_J=int(case.n * weak_cfg["center_fraction"]),
        N_lin=case.d * weak_cfg["N_lin_over_d"],
        control_variate=cv_cfg,
        **weak_cfg["adp"],
    )
    solver = ADP_solver(solve_grassman, **weak_cfg["solver"])

    t0 = time.perf_counter()
    model = ADP_multi_index(case.m, config=config, solver=solver).fit(x, y)
    elapsed = time.perf_counter() - t0

    vals = metrics(model.basis_, truth)
    edr_ok = min(metrics(t["basis"], truth)["projector_distance"] for t in model.trace_)
    cv_rows = [t["control_variate"] for t in model.trace_ if "control_variate" in t]

    return {
        "family": fam_name,
        "seed": seed,
        "arm": "grass_cv",
        "edr": float(vals["projector_distance"]),
        "edr_ok": float(edr_ok),
        "worst": float(vals["max_sin_angle"]),
        "seconds": elapsed,
        "mean_eta": float(np.mean([c["eta_used"] for c in cv_rows])),
        "mean_vr": float(np.mean([c["var_ratio"] for c in cv_rows])),
        "mean_r2": float(np.mean([c["oof_r2"] for c in cv_rows])),
    }


def main() -> None:
    weak_cfg = json.loads((WEAK_DIR / "config.json").read_text(encoding="utf-8"))
    seeds = list(weak_cfg["sets"]["test"]["seeds"])
    families = [c.name.removeprefix("family-") for c in catalog("seven-families")]
    tasks = [(fam, s) for fam in families for s in seeds]

    cv_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            cv_rows.append(fut.result())
    total_s = time.perf_counter() - t0

    # Load existing grass / mave / p1 results from 2026-12-12_grassmann-weak/outputs/raw/test.
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = defaultdict(list)
    for p in glob.glob(str(WEAK_DIR / "outputs" / "raw" / "test" / "*.json")):
        d = json.load(open(p, encoding="utf-8"))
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
    for r in cv_rows:
        grouped[(r["family"], "grass_cv")].append(r)

    summary: dict[str, Any] = {}
    for fam in families:
        summary[fam] = {}
        for arm in ("grass", "grass_cv", "p1", "mave"):
            vals = grouped[(fam, arm)]
            entry = {
                "n": len(vals),
                "edr_mean": float(np.mean([v["edr"] for v in vals])),
                "edr_std": float(np.std([v["edr"] for v in vals])),
                "edr_ok_mean": float(np.mean([v["edr_ok"] for v in vals])),
                "worst_mean": float(np.mean([v["worst"] for v in vals])),
                "sec_mean": float(np.mean([v["seconds"] for v in vals])),
            }
            if arm == "grass_cv":
                entry["eta_mean"] = float(np.mean([v["mean_eta"] for v in vals]))
                entry["vr_mean"] = float(np.mean([v["mean_vr"] for v in vals]))
                entry["r2_mean"] = float(np.mean([v["mean_r2"] for v in vals]))
            summary[fam][arm] = entry

    out_path = EXP_DIR / "outputs" / "seven_families.json"
    out_path.write_text(
        json.dumps({"total_time_s": total_s, "summary": summary, "cv_rows": cv_rows}, indent=2),
        encoding="utf-8",
    )

    print(f"Done in {total_s:.1f}s -> {out_path}\n")
    print(f"{'family':15s} | {'grass':18s} | {'grass_cv':18s} | {'p1':18s} | {'mave':18s} | {'vr/r2':11s}")
    print("-" * 108)
    for fam in families:
        s = summary[fam]
        g, c, p1, mv = s["grass"], s["grass_cv"], s["p1"], s["mave"]
        print(
            f"{fam:15s} | "
            f"{g['edr_mean']:.3f} ({g['worst_mean']:.3f}) | "
            f"{c['edr_mean']:.3f} ({c['worst_mean']:.3f}) | "
            f"{p1['edr_mean']:.3f} ({p1['worst_mean']:.3f}) | "
            f"{mv['edr_mean']:.3f} ({mv['worst_mean']:.3f}) | "
            f"{c['vr_mean']:.2f}/{c['r2_mean']:.2f}"
        )

    non_osc = [f for f in families if f != "oscillatory"]
    print("-" * 108)
    for label, subset in [("mean_6_nonosc", non_osc), ("mean_all_7", families)]:
        row = f"{label:15s}"
        for arm in ("grass", "grass_cv", "p1", "mave"):
            edr = float(np.mean([summary[f][arm]["edr_mean"] for f in subset]))
            worst = float(np.mean([summary[f][arm]["worst_mean"] for f in subset]))
            row += f" | {edr:.3f} ({worst:.3f})"
        print(row)


if __name__ == "__main__":
    main()
