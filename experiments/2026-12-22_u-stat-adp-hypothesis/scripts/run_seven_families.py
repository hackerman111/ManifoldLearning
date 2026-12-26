"""Compare U_pool and U_resid (Idea 1) against grass / grass_cv / p1 / MEANMAVE on the 7-families (m=3) test set."""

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

import numpy as np  # noqa: E402

EXP_DIR = Path(__file__).resolve().parent.parent
ROOT = EXP_DIR.parent.parent
WEAK_DIR = ROOT / "experiments" / "2026-12-12_grassmann-weak"
CV_DIR = ROOT / "experiments" / "2026-12-15_adp-grassmann-control-variate"
SRC_DIR = WEAK_DIR / "outputs" / "source"
sys.path[:0] = [str(ROOT), str(SRC_DIR), str(Path(__file__).resolve().parent)]

from ADP.core.ADP_Config import ADP_Config  # noqa: E402
from ADP.engine.common.index_fit import fit_index  # noqa: E402
from ADP.engine.common.logger import IndexProfiler  # noqa: E402
from design import catalog, generate, metrics  # noqa: E402
from u_stat_solver import (  # noqa: E402
    UStatPayload,
    build_ustat_statistics,
    solve_ustat_grassmann,
)


def _run_one(task: tuple[str, int, str]) -> dict[str, Any]:
    fam_name, seed, arm_name = task
    mode = "hollow_pool" if arm_name == "u_pool" else "hollow_resid"
    weak_cfg = json.loads((WEAK_DIR / "config.json").read_text(encoding="utf-8"))
    spec = weak_cfg["sets"]["test"]

    items = {item.name.removeprefix("family-"): item for item in catalog("seven-families")}
    case = replace(items[fam_name], n=spec["n"], d=spec["d"], noise=spec["noise"][0])
    x, y, truth = generate(case, seed)

    method_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]) % (
        2**31 - 1
    )
    config = ADP_Config(
        seed=method_seed,
        N_J=int(case.n * weak_cfg["center_fraction"]),
        N_lin=case.d * weak_cfg["N_lin_over_d"],
        **weak_cfg["adp"],
    )

    payload_box: dict[str, UStatPayload] = {}
    last_basis: list[np.ndarray | None] = [None]

    def _stats_fn(
        tr_X: np.ndarray,
        tr_Y: np.ndarray,
        weights: Any,
        directions: np.ndarray,
        *,
        batch_size: int = 32,
        normalized: bool = False,
    ):
        stats, payload = build_ustat_statistics(
            tr_X,
            tr_Y,
            weights,
            directions,
            mode=mode,
            basis_prev=last_basis[0],
            batch_size=batch_size,
            normalized=normalized,
        )
        payload_box["current"] = payload
        return stats

    def _solve_fn(index: np.ndarray, statistics: Any, **metric_context: object):
        payload = payload_box["current"]
        res = solve_ustat_grassmann(
            index,
            statistics.U,
            statistics.I,
            payload.S_mat,
            mass=statistics.mass if config.estimator == "new" else None,
            local_ridge=0.0,
            max_iter=45,
            tol=1e-6,
            debias_spectrum=False,
        )
        last_basis[0] = res.index.T.copy()
        return res

    t0 = time.perf_counter()
    profiler = IndexProfiler()
    fitted = fit_index(
        x,
        y,
        config=config,
        mode="multi",
        index_dim=case.m,
        profiler=profiler,
        solve=_solve_fn,
        statistics_function=_stats_fn,
        trace_indices=True,
    )
    elapsed = time.perf_counter() - t0
    basis = fitted.index.T
    trace = list(fitted.metadata["trace"])  # type: ignore[arg-type]

    vals = metrics(basis, truth)
    edr_ok = min(metrics(t["basis"], truth)["projector_distance"] for t in trace)
    return {
        "family": fam_name,
        "seed": seed,
        "arm": arm_name,
        "edr": float(vals["projector_distance"]),
        "edr_ok": float(edr_ok),
        "worst": float(vals["max_sin_angle"]),
        "seconds": elapsed,
    }


def main() -> None:
    weak_cfg = json.loads((WEAK_DIR / "config.json").read_text(encoding="utf-8"))
    seeds = list(weak_cfg["sets"]["test"]["seeds"])
    families = [c.name.removeprefix("family-") for c in catalog("seven-families")]
    arms_new = ["u_pool", "u_resid"]
    tasks = [(fam, s, arm) for arm in arms_new for fam in families for s in seeds]

    new_rows: list[dict[str, Any]] = []
    t0 = time.perf_counter()
    with ProcessPoolExecutor(max_workers=min(6, os.cpu_count() or 4)) as ex:
        futs = [ex.submit(_run_one, t) for t in tasks]
        for fut in as_completed(futs):
            new_rows.append(fut.result())
    total_s = time.perf_counter() - t0

    # Load existing grass / mave / p1 / grass_cv results for apples-to-apples table.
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
    cv_path = CV_DIR / "outputs" / "seven_families.json"
    if cv_path.exists():
        cv_data = json.loads(cv_path.read_text(encoding="utf-8"))
        for r in cv_data.get("rows", []):
            grouped[(r["family"], "grass_cv")].append(r)
    for r in new_rows:
        grouped[(r["family"], r["arm"])].append(r)

    arms_show = ["grass", "u_pool", "u_resid", "grass_cv", "p1", "mave"]
    print(f"Completed {len(new_rows)} runs in {total_s:.1f}s\n")
    hdr = f"{'Family':15s} | " + " | ".join(f"{a:16s}" for a in arms_show)
    print(hdr)
    print("-" * len(hdr))
    summary: dict[str, dict[str, Any]] = {}
    for fam in families:
        row_str = f"{fam:15s} | "
        summary[fam] = {}
        parts = []
        for a in arms_show:
            rs = grouped[(fam, a)]
            if rs:
                e = float(np.mean([r["edr"] for r in rs]))
                w = float(np.mean([r["worst"] for r in rs]))
                ok = float(np.mean([r["edr_ok"] for r in rs]))
                summary[fam][a] = {"edr": e, "edr_ok": ok, "worst": w, "n": len(rs)}
                parts.append(f"{e:.3f} ({w:.3f})")
            else:
                parts.append("     ---        ")
        print(row_str + " | ".join(f"{p:16s}" for p in parts))

    # Means across 6 non-oscillatory and all 7 families.
    non_osc = [f for f in families if f != "oscillatory"]
    for label, flist in (("Mean (6 non-osc)", non_osc), ("Mean (all 7)", families)):
        parts = []
        for a in arms_show:
            es = [summary[f][a]["edr"] for f in flist if a in summary[f]]
            ws = [summary[f][a]["worst"] for f in flist if a in summary[f]]
            parts.append(f"{np.mean(es):.3f} ({np.mean(ws):.3f})" if es else "---")
        print("-" * len(hdr))
        print(f"{label:15s} | " + " | ".join(f"{p:16s}" for p in parts))

    out_path = EXP_DIR / "outputs" / "seven_families.json"
    out_path.write_text(
        json.dumps({"total_seconds": total_s, "summary": summary, "rows": new_rows}, indent=2),
        encoding="utf-8",
    )
    print(f"\nSaved to {out_path}")


if __name__ == "__main__":
    main()
