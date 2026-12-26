"""Ablation of Residual-Hollow (U_resid) and Window-Pooled Residual-Hollow (U_pool) on Suite A & B."""

from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path
from typing import Any

import numpy as np

EXP_DIR = Path(__file__).resolve().parent.parent
ROOT = EXP_DIR.parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ADP.core.ADP_Config import ADP_Config, epanechnikov  # noqa: E402
from ADP.engine.common.index_fit import fit_index  # noqa: E402
from ADP.engine.common.logger import IndexProfiler  # noqa: E402
from ADP.engine.multi_index.ADP_multi_index_engine import subspace_distance  # noqa: E402
from run_benchmark import _axis_capture, _eval_link, _generate_design, _summarize  # noqa: E402
from u_stat_solver import (  # noqa: E402
    UStatPayload,
    build_ustat_statistics,
    solve_ustat_grassmann,
)

CONFIG_PATH = EXP_DIR / "config.json"
OUT_DIR = EXP_DIR / "outputs"


def run_resid_arm(
    X: np.ndarray,
    Y: np.ndarray,
    m: int,
    cfg: ADP_Config,
    mode: str,
    common: dict[str, Any],
) -> tuple[np.ndarray, list[dict[str, Any]], int, float]:
    t0 = time.perf_counter()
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
            mass=statistics.mass if cfg.estimator == "new" else None,
            local_ridge=0.0,
            max_iter=common["ustat_max_iter"],
            tol=common["ustat_tol"],
            debias_spectrum=False,
        )
        last_basis[0] = res.index.T.copy()
        return res

    profiler = IndexProfiler()
    fitted = fit_index(
        X,
        Y,
        config=cfg,
        mode="multi",
        index_dim=m,
        profiler=profiler,
        solve=_solve_fn,
        statistics_function=_stats_fn,
        trace_indices=True,
    )
    elapsed = time.perf_counter() - t0
    trace = list(fitted.metadata["trace"])  # type: ignore[arg-type]
    sel_iter = int(fitted.metadata["selected_iteration"])  # type: ignore[arg-type]
    return fitted.index.T, trace, sel_iter, elapsed


def main() -> None:
    cfg_raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    prev_res = json.loads((OUT_DIR / "results.json").read_text(encoding="utf-8"))
    common = cfg_raw["common"]
    sa = cfg_raw["suite_a_weak_axis"]
    sb = cfg_raw["suite_b_multi_index"]
    n = cfg_raw["n"]
    sigma_x = cfg_raw["sigma_x"]

    new_arms = [("U_resid", "hollow_resid"), ("U_pool", "hollow_pool")]

    suite_a_cases = [
        ("MI3-imbal-d25-s03", "imbal3", sa["sigma"], sa["seeds"]),
        ("MI3-imbal-d25-s00", "imbal3", 0.0, sa["noiseless_seeds"]),
        ("MI3-linstrong-d25-s03", "imbal3_lin_strong", sa["sigma"], sa["seeds"]),
    ]

    print("=== SUITE A: Residual-Hollow & Pooled-Residual-Hollow ===")
    for cname, fn, sig, seeds in suite_a_cases:
        print(f"\n--- {cname} (sigma={sig}, {len(seeds)} seeds) ---")
        base_rows = prev_res["suite_a"][cname]["ADP_Grassmann"]["rows"]
        for arm_name, mode in new_arms:
            rows = []
            for s in seeds:
                rng = np.random.default_rng(1000 + s)
                X = _generate_design(rng, n, sa["d"], sigma_x, sa["tau"])
                Q, _ = np.linalg.qr(rng.standard_normal((sa["d"], sa["m"])))
                B_true = Q
                Y = _eval_link(fn, X @ B_true) + sig * rng.standard_normal(n)

                adp_cfg = ADP_Config(
                    seed=2000 + s,
                    N_loc=sa["N_loc"],
                    N_J=common["N_J"],
                    N_phi=sa["N_phi"],
                    h_min=sa["h_min"],
                    lambda_penalty=common["lambda_penalty"],
                    center_displacement=common["center_displacement"],
                    kernel=epanechnikov,
                    select_step="best",
                )
                basis, trace, sel_k, sec = run_resid_arm(X, Y, sa["m"], adp_cfg, mode, common)
                d_sel = float(subspace_distance(basis, B_true))
                a3_sel = _axis_capture(basis, B_true[:, 2])
                d_trace = [float(subspace_distance(t["basis"], B_true)) for t in trace]
                a3_trace = [_axis_capture(t["basis"], B_true[:, 2]) for t in trace]
                best_idx = int(np.argmin(d_trace))
                rows.append(
                    {
                        "seed": s,
                        "d_sel": d_sel,
                        "d_ok": d_trace[best_idx],
                        "a3_sel": a3_sel,
                        "a3_ok": a3_trace[best_idx],
                        "sel_k": sel_k,
                        "ok_k": best_idx,
                        "n_steps": len(trace),
                        "seconds": sec,
                    }
                )
            prev_res["suite_a"][cname][arm_name] = {
                "summary": _summarize(rows, has_a3=True),
                "rows": rows,
            }

        print(
            f"{'Arm':18s} | {'D_sel':15s} | {'D_ok':15s} | {'A3_sel':15s} | {'A3_ok':15s} | wins(sel/ok) | time"
        )
        print("-" * 108)
        for arm in ("ADP_Grassmann", "U_hollow", "U_resid", "U_pool"):
            sm = prev_res["suite_a"][cname][arm]["summary"]
            rows = prev_res["suite_a"][cname][arm]["rows"]
            w_sel = sum(r["d_sel"] < b["d_sel"] for r, b in zip(rows, base_rows, strict=True))
            w_ok = sum(r["d_ok"] < b["d_ok"] for r, b in zip(rows, base_rows, strict=True))
            print(
                f"{arm:18s} | {sm['d_sel_mean']:.3f} +/- {sm['d_sel_std']:.3f} | "
                f"{sm['d_ok_mean']:.3f} +/- {sm['d_ok_std']:.3f} | "
                f"{sm['a3_sel_mean']:.3f} +/- {sm['a3_sel_std']:.3f} | "
                f"{sm['a3_ok_mean']:.3f} +/- {sm['a3_ok_std']:.3f} | "
                f"{w_sel:2d}/{len(rows):2d} / {w_ok:2d}/{len(rows):2d}  | {sm['time_mean']:.2f}s"
            )

    print("\n=== SUITE B: Residual-Hollow & Pooled-Residual-Hollow ===")
    for case in sb["cases"]:
        cname = case["name"]
        for arm_name, mode in new_arms:
            rows = []
            for s in sb["seeds"]:
                rng = np.random.default_rng(3000 + s)
                X = _generate_design(rng, n, case["d"], sigma_x, case["tau"])
                Q, _ = np.linalg.qr(rng.standard_normal((case["d"], case["m"])))
                B_true = Q
                Y = _eval_link(case["fn"], X @ B_true) + case["sigma"] * rng.standard_normal(n)

                adp_cfg = ADP_Config(
                    seed=4000 + s,
                    N_loc=sb["N_loc"],
                    N_J=common["N_J"],
                    N_phi=sb["N_phi"],
                    h_min=3.0 * sigma_x / math.sqrt(n),
                    lambda_penalty=common["lambda_penalty"],
                    center_displacement=common["center_displacement"],
                    kernel=epanechnikov,
                    select_step="best",
                )
                basis, trace, sel_k, sec = run_resid_arm(X, Y, case["m"], adp_cfg, mode, common)
                d_sel = float(subspace_distance(basis, B_true))
                d_trace = [float(subspace_distance(t["basis"], B_true)) for t in trace]
                best_idx = int(np.argmin(d_trace))
                rows.append(
                    {
                        "seed": s,
                        "d_sel": d_sel,
                        "d_ok": d_trace[best_idx],
                        "sel_k": sel_k,
                        "ok_k": best_idx,
                        "seconds": sec,
                    }
                )
            prev_res["suite_b"][cname][arm_name] = {
                "summary": _summarize(rows, has_a3=False),
                "rows": rows,
            }
        line = f"{cname:18s}"
        for arm in ("ADP_Grassmann", "U_hollow", "U_resid", "U_pool"):
            sm = prev_res["suite_b"][cname][arm]["summary"]
            line += f" | {arm}: {sm['d_sel_mean']:.3f}({sm['d_ok_mean']:.3f})"
        print(line)

    (OUT_DIR / "results.json").write_text(json.dumps(prev_res, indent=2), encoding="utf-8")
    print(f"\nUpdated {OUT_DIR / 'results.json'}")


if __name__ == "__main__":
    main()
