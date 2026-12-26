"""End-to-end multi-step benchmark for Idea 1 (Hollow U-stat & Split-Bilinear ADP_Grassmann)."""

from __future__ import annotations

import json
import math
import subprocess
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
from ADP.core.ADP_Solver import ADP_solver  # noqa: E402
from ADP.core.multi.ADP_multi_index import ADP_multi_index  # noqa: E402
from ADP.engine.common.index_fit import fit_index  # noqa: E402
from ADP.engine.common.logger import IndexProfiler  # noqa: E402
from ADP.engine.multi_index.ADP_multi_index_engine import subspace_distance  # noqa: E402
from ADP.solver.grassman import solve as solve_grassman  # noqa: E402
from u_stat_solver import (  # noqa: E402
    UStatPayload,
    build_ustat_statistics,
    solve_ustat_grassmann,
)

CONFIG_PATH = EXP_DIR / "config.json"
OUT_DIR = EXP_DIR / "outputs"


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"], cwd=ROOT, text=True
            ).strip()
        )
    except Exception:
        return "unknown"


def _generate_design(
    rng: np.random.Generator, n: int, d: int, sigma_x: float, tau: float
) -> np.ndarray:
    xi_0 = rng.standard_normal(d)
    xi = rng.standard_normal((n, d))
    return sigma_x * (tau * xi_0[None, :] + (1.0 - tau) * xi)


def _eval_link(fn: str, Z: np.ndarray) -> np.ndarray:
    if fn == "add2":
        return Z[:, 0] ** 2 + np.sin(2.0 * Z[:, 1])
    if fn == "mult2":
        return Z[:, 0] * np.sin(2.0 * Z[:, 1])
    if fn == "imbal3":
        return np.sin(Z[:, 0]) + 0.5 * (Z[:, 1] ** 2) + 0.35 * np.tanh(Z[:, 2])
    if fn == "imbal3_lin_strong":
        c1 = math.sqrt(0.5 * (1.0 + math.exp(-2.0)))
        c2 = 1.0
        return c1 * Z[:, 0] + c2 * Z[:, 1] + 0.35 * np.tanh(Z[:, 2])
    raise ValueError(f"unknown fn: {fn}")


def _axis_capture(basis: np.ndarray, b_true: np.ndarray) -> float:
    return float(min(1.0, np.linalg.norm(basis.T @ b_true)))


def _run_arm(
    X: np.ndarray,
    Y: np.ndarray,
    m: int,
    cfg: ADP_Config,
    arm: str,
    common: dict[str, Any],
    seed: int,
) -> tuple[np.ndarray, list[dict[str, Any]], int, float, dict[str, float]]:
    t0 = time.perf_counter()
    if arm == "ADP_Grassmann":
        solver = ADP_solver(
            solve_grassman,
            max_steps=common["grassmann_max_steps"],
            tol=common["grassmann_tol"],
        )
        model = ADP_multi_index(m, cfg, solver=solver).fit(X, Y)
        elapsed = time.perf_counter() - t0
        return (
            model.basis_,
            list(model.trace_),
            int(model.effective_parameters_["selected_iteration"]),
            elapsed,
            {},
        )

    # Custom U-statistic / Split-Bilinear arm using the exact same outer loop (fit_index).
    mode_map = {
        "U_hollow": ("hollow_kappa", 2, False),
        "U_hollow_debspec": ("hollow_kappa", 2, True),
        "U_split5": ("split_k", 5, False),
    }
    mode, n_folds, debias_spec = mode_map[arm]
    payload_box: dict[str, UStatPayload] = {}
    step_counter = [0]
    clamped_log: list[float] = []
    skipped_log: list[int] = []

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
            n_folds=n_folds,
            fold_seed=10000 * seed + step_counter[0],
            batch_size=batch_size,
            normalized=normalized,
        )
        step_counter[0] += 1
        payload_box["current"] = payload
        clamped_log.append(payload.clamped_kappa_frac)
        skipped_log.append(payload.skipped_centers)
        return stats

    def _solve_fn(index: np.ndarray, statistics: Any, **metric_context: object):
        payload = payload_box["current"]
        return solve_ustat_grassmann(
            index,
            statistics.U,
            statistics.I,
            payload.S_mat,
            mass=statistics.mass if cfg.estimator == "new" else None,
            local_ridge=0.0,
            max_iter=common["ustat_max_iter"],
            tol=common["ustat_tol"],
            debias_spectrum=debias_spec,
        )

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
    extra = {
        "mean_clamped_kappa": float(np.mean(clamped_log)) if clamped_log else 0.0,
        "mean_skipped_centers": float(np.mean(skipped_log)) if skipped_log else 0.0,
    }
    return fitted.index.T, trace, sel_iter, elapsed, extra


def _summarize(rows: list[dict[str, Any]], has_a3: bool = False) -> dict[str, float]:
    out = {
        "n_seeds": len(rows),
        "d_sel_mean": float(np.mean([r["d_sel"] for r in rows])),
        "d_sel_std": float(np.std([r["d_sel"] for r in rows])),
        "d_ok_mean": float(np.mean([r["d_ok"] for r in rows])),
        "d_ok_std": float(np.std([r["d_ok"] for r in rows])),
        "time_mean": float(np.mean([r["seconds"] for r in rows])),
    }
    if has_a3:
        out["a3_sel_mean"] = float(np.mean([r["a3_sel"] for r in rows]))
        out["a3_sel_std"] = float(np.std([r["a3_sel"] for r in rows]))
        out["a3_ok_mean"] = float(np.mean([r["a3_ok"] for r in rows]))
        out["a3_ok_std"] = float(np.std([r["a3_ok"] for r in rows]))
    return out


def main() -> None:
    cfg_raw = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    common = cfg_raw["common"]
    sa = cfg_raw["suite_a_weak_axis"]
    sb = cfg_raw["suite_b_multi_index"]
    n = cfg_raw["n"]
    sigma_x = cfg_raw["sigma_x"]

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    results: dict[str, Any] = {
        "git_sha": _git_sha(),
        "suite_a": {},
        "suite_b": {},
    }

    # --- Suite A: Weak-axis dissection (A1: imbal3 s=0.3, A2: imbal3 s=0, A3: linstrong s=0.3) ---
    suite_a_cases = [
        ("MI3-imbal-d25-s03", "imbal3", sa["sigma"], sa["seeds"]),
        ("MI3-imbal-d25-s00", "imbal3", 0.0, sa["noiseless_seeds"]),
        ("MI3-linstrong-d25-s03", "imbal3_lin_strong", sa["sigma"], sa["seeds"]),
    ]
    arms_a = ["ADP_Grassmann", "U_hollow", "U_hollow_debspec", "U_split5"]

    print("=== SUITE A: Weak-axis Dissection (d=25, m=3, N_loc=30, N_phi=12, h_min=0.5) ===")
    for cname, fn, sig, seeds in suite_a_cases:
        print(f"\n--- {cname} (sigma={sig}, {len(seeds)} seeds) ---")
        per_arm: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_a}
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
            for arm in arms_a:
                basis, trace, sel_k, sec, extra = _run_arm(
                    X, Y, sa["m"], adp_cfg, arm, common, s
                )
                d_sel = float(subspace_distance(basis, B_true))
                a3_sel = _axis_capture(basis, B_true[:, 2])
                d_trace = [float(subspace_distance(t["basis"], B_true)) for t in trace]
                a3_trace = [_axis_capture(t["basis"], B_true[:, 2]) for t in trace]
                best_idx = int(np.argmin(d_trace))
                per_arm[arm].append(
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
                        **extra,
                    }
                )

        results["suite_a"][cname] = {
            arm: {"summary": _summarize(rows, has_a3=True), "rows": rows}
            for arm, rows in per_arm.items()
        }
        base_rows = per_arm["ADP_Grassmann"]
        print(
            f"{'Arm':18s} | {'D_sel':15s} | {'D_ok':15s} | {'A3_sel':15s} | {'A3_ok':15s} | wins(sel/ok) | time"
        )
        print("-" * 108)
        for arm in arms_a:
            sm = results["suite_a"][cname][arm]["summary"]
            rows = per_arm[arm]
            w_sel = sum(r["d_sel"] < b["d_sel"] for r, b in zip(rows, base_rows, strict=True))
            w_ok = sum(r["d_ok"] < b["d_ok"] for r, b in zip(rows, base_rows, strict=True))
            print(
                f"{arm:18s} | {sm['d_sel_mean']:.3f} +/- {sm['d_sel_std']:.3f} | "
                f"{sm['d_ok_mean']:.3f} +/- {sm['d_ok_std']:.3f} | "
                f"{sm['a3_sel_mean']:.3f} +/- {sm['a3_sel_std']:.3f} | "
                f"{sm['a3_ok_mean']:.3f} +/- {sm['a3_ok_std']:.3f} | "
                f"{w_sel:2d}/{len(rows):2d} / {w_ok:2d}/{len(rows):2d}  | {sm['time_mean']:.2f}s"
            )

    # --- Suite B: General multiindex.tex MI2 tasks ---
    arms_b = ["ADP_Grassmann", "U_hollow", "U_hollow_debspec"]
    print("\n=== SUITE B: General multiindex.tex MI2 Tasks (5 seeds, N_loc=20, N_phi=40) ===")
    for case in sb["cases"]:
        cname = case["name"]
        per_arm_b: dict[str, list[dict[str, Any]]] = {a: [] for a in arms_b}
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
            for arm in arms_b:
                basis, trace, sel_k, sec, extra = _run_arm(
                    X, Y, case["m"], adp_cfg, arm, common, s
                )
                d_sel = float(subspace_distance(basis, B_true))
                d_trace = [float(subspace_distance(t["basis"], B_true)) for t in trace]
                best_idx = int(np.argmin(d_trace))
                per_arm_b[arm].append(
                    {
                        "seed": s,
                        "d_sel": d_sel,
                        "d_ok": d_trace[best_idx],
                        "sel_k": sel_k,
                        "ok_k": best_idx,
                        "seconds": sec,
                        **extra,
                    }
                )
        results["suite_b"][cname] = {
            arm: {"summary": _summarize(rows, has_a3=False), "rows": rows}
            for arm, rows in per_arm_b.items()
        }
        line = f"{cname:18s}"
        for arm in arms_b:
            sm = results["suite_b"][cname][arm]["summary"]
            line += f" | {arm}: {sm['d_sel_mean']:.3f}({sm['d_ok_mean']:.3f})"
        print(line)

    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(results, indent=2), encoding="utf-8")
    print(f"\nSaved full results to {out_path}")


if __name__ == "__main__":
    main()
