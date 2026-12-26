"""Benchmark Direct WLS (without average derivative) vs ADP (with average derivative trick)."""

from __future__ import annotations

import json
import subprocess
import time
from pathlib import Path
from typing import Any

import numpy as np

from ADP.core.ADP_Config import ADP_Config
from ADP.core.ADP_Solver import ADP_solver
from ADP.core.multi.ADP_multi_index import ADP_multi_index
from ADP.core.single.ADP_single_index import ADP_single_index
from ADP.engine.multi_index.ADP_multi_index_engine import subspace_distance
from ADP.solver.direct_wls import solve as solve_direct_wls
from ADP.solver.grassman import solve as solve_grassman
from ADP.solver.loo1_wls import solve as solve_loo1_wls
from ADP.solver.LSMR import solve as solve_lsmr

EXP_DIR = Path(__file__).resolve().parent.parent
CONFIG_PATH = EXP_DIR / "config.json"
OUT_DIR = EXP_DIR / "outputs"


def _git_sha() -> str:
    try:
        return (
            subprocess.check_output(
                ["git", "rev-parse", "--short", "HEAD"],
                cwd=EXP_DIR.parent.parent,
                text=True,
            )
            .strip()
        )
    except Exception:
        return "unknown"


def _generate_design(
    rng: np.random.Generator, n: int, d: int, sigma_x: float, tau: float
) -> np.ndarray:
    """Design from multiindex.tex eq. (485): X_i = sigma_X (tau xi_0 + (1 - tau) xi_i)."""
    xi_0 = rng.standard_normal(d)
    xi = rng.standard_normal((n, d))
    return sigma_x * (tau * xi_0[None, :] + (1.0 - tau) * xi)


def _eval_link(fn: str, Z: np.ndarray) -> np.ndarray:
    if fn == "sin3":
        return np.sin(3.0 * Z[:, 0])
    if fn == "xsin3":
        return Z[:, 0] * np.sin(3.0 * Z[:, 0])
    if fn == "add2":
        return Z[:, 0] ** 2 + np.sin(2.0 * Z[:, 1])
    if fn == "mult2":
        return Z[:, 0] * np.sin(2.0 * Z[:, 1])
    if fn == "imbal3":
        return np.sin(Z[:, 0]) + 0.5 * (Z[:, 1] ** 2) + 0.35 * np.tanh(Z[:, 2])
    raise ValueError(f"unknown link function: {fn}")


def _epsilon_multi(B_hat: np.ndarray, B_true: np.ndarray) -> float:
    """Discrepancy eps(P, P*) = ||P (I - P*^T P*)||_F^2 from multiindex.tex eq. (1250)."""
    # B_hat, B_true have shape (d, m) with orthonormal columns.
    m = B_true.shape[1]
    proj_overlap = B_hat.T @ B_true
    return float(max(0.0, m - np.sum(proj_overlap * proj_overlap)))


def run_single_case(
    case: dict[str, Any],
    seeds: list[int],
    n: int,
    sigma_x: float,
    si_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    d = int(case["d"])
    sigma = float(case["sigma"])
    tau = float(case["tau"])
    fn = str(case["fn"])
    n_loc = int(case.get("N_loc", si_cfg["N_loc"]))
    n_lin = d + 3 * n_loc
    h_min = 3.0 * sigma_x / np.sqrt(n)

    for seed in seeds:
        rng = np.random.default_rng(10_000 + seed)
        X = _generate_design(rng, n, d, sigma_x, tau)
        beta_true = rng.standard_normal(d)
        beta_true /= np.linalg.norm(beta_true)
        Z = (X @ beta_true)[:, None]
        Y = _eval_link(fn, Z) + sigma * rng.standard_normal(n)

        common = dict(
            seed=20_000 + seed,
            N_loc=n_loc,
            N_lin=n_lin,
            N_J=int(si_cfg["N_J"]),
            lambda_penalty=float(si_cfg["lambda_penalty"]),
            center_displacement=float(si_cfg["center_displacement"]),
            a=float(si_cfg["a"]),
            h_min=h_min,
            select_step="best",
        )

        methods = [
            (
                "ADP_LSMR",
                ADP_Config(estimator="new", N_phi=int(si_cfg["N_phi"]), **common),
                ADP_solver(solve_lsmr, max_steps=int(si_cfg["max_steps"]), tol=1e-6),
            ),
            (
                "Direct_WLS",
                ADP_Config(estimator="direct_wls", **common),
                ADP_solver(solve_direct_wls, max_steps=int(si_cfg["max_steps"]), tol=1e-6),
            ),
        ]

        for method_name, cfg, solver in methods:
            t0 = time.perf_counter()
            model = ADP_single_index(cfg, solver=solver).fit(X, Y)
            elapsed = time.perf_counter() - t0
            cos_init = abs(float(model.result_.beta_init @ beta_true))
            cos_best = abs(float(model.beta_ @ beta_true))
            cos_last = abs(float(model.trace_[-1]["beta"] @ beta_true))
            rows.append(
                {
                    "mode": "single",
                    "case": case["name"],
                    "fn": fn,
                    "d": d,
                    "m": 1,
                    "sigma": sigma,
                    "tau": tau,
                    "seed": seed,
                    "method": method_name,
                    "cos_init": cos_init,
                    "cos_best": cos_best,
                    "cos_last": cos_last,
                    "steps": len(model.trace_),
                    "selected_k": int(model.effective_parameters_["selected_iteration"]),
                    "time_s": elapsed,
                }
            )
    return rows


def run_multi_case(
    case: dict[str, Any],
    seeds: list[int],
    n: int,
    sigma_x: float,
    mi_cfg: dict[str, Any],
) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    d = int(case["d"])
    m = int(case["m"])
    sigma = float(case["sigma"])
    tau = float(case["tau"])
    fn = str(case["fn"])
    n_loc = int(case.get("N_loc", mi_cfg["N_loc"]))
    n_phi = int(case.get("N_phi", mi_cfg["N_phi"]))
    n_lin = d + 3 * n_loc
    a = 2.0 ** (1.0 / m)
    h_min = 3.0 * sigma_x / np.sqrt(n)

    for seed in seeds:
        rng = np.random.default_rng(30_000 + seed)
        X = _generate_design(rng, n, d, sigma_x, tau)
        B_true, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
        Z = X @ B_true
        Y = _eval_link(fn, Z) + sigma * rng.standard_normal(n)

        common = dict(
            seed=40_000 + seed,
            N_loc=n_loc,
            N_lin=n_lin,
            N_J=int(mi_cfg["N_J"]),
            lambda_penalty=float(mi_cfg["lambda_penalty"]),
            center_displacement=float(mi_cfg["center_displacement"]),
            a=a,
            h_min=h_min,
            select_step="best",
        )

        methods = [
            (
                "ADP_LSMR",
                ADP_Config(estimator="new", N_phi=n_phi, **common),
                ADP_solver(solve_lsmr, max_steps=int(mi_cfg["max_steps"]), tol=1e-6),
            ),
            (
                "ADP_Grassmann",
                ADP_Config(estimator="new", N_phi=n_phi, **common),
                ADP_solver(solve_grassman, max_steps=20, tol=1e-6),
            ),
            (
                "Direct_WLS",
                ADP_Config(estimator="direct_wls", **common),
                ADP_solver(solve_direct_wls, max_steps=int(mi_cfg["max_steps"]), tol=1e-6),
            ),
            (
                "LOO1_WLS",
                ADP_Config(estimator="loo1_wls", **common),
                ADP_solver(solve_loo1_wls),
            ),
        ]

        for method_name, cfg, solver in methods:
            t0 = time.perf_counter()
            try:
                model = ADP_multi_index(m, cfg, solver=solver).fit(X, Y)
                elapsed = time.perf_counter() - t0
                dist_init = subspace_distance(model.result_.beta_init, B_true)
                dist_best = subspace_distance(model.basis_, B_true)
                dist_last = subspace_distance(model.trace_[-1]["basis"], B_true)
                eps_best = _epsilon_multi(model.basis_, B_true)
                eps_last = _epsilon_multi(model.trace_[-1]["basis"], B_true)
                rows.append(
                    {
                        "mode": "multi",
                        "case": case["name"],
                        "fn": fn,
                        "d": d,
                        "m": m,
                        "sigma": sigma,
                        "tau": tau,
                        "seed": seed,
                        "method": method_name,
                        "dist_init": dist_init,
                        "dist_best": dist_best,
                        "dist_last": dist_last,
                        "eps_best": eps_best,
                        "eps_last": eps_last,
                        "steps": len(model.trace_),
                        "selected_k": int(model.effective_parameters_["selected_iteration"]),
                        "time_s": elapsed,
                        "error": None,
                    }
                )
            except Exception as exc:
                rows.append(
                    {
                        "mode": "multi",
                        "case": case["name"],
                        "fn": fn,
                        "d": d,
                        "m": m,
                        "sigma": sigma,
                        "tau": tau,
                        "seed": seed,
                        "method": method_name,
                        "error": repr(exc),
                        "time_s": time.perf_counter() - t0,
                    }
                )
    return rows


def main() -> None:
    cfg = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    seeds = list(cfg["seeds"])
    n = int(cfg["n"])
    sigma_x = float(cfg["sigma_x"])

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    all_rows: list[dict[str, Any]] = []

    print("=== SINGLE-INDEX BENCHMARKS ===")
    for case in cfg["single_index"]["cases"]:
        case_rows = run_single_case(case, seeds, n, sigma_x, cfg["single_index"])
        all_rows.extend(case_rows)
        by_m: dict[str, list[dict[str, Any]]] = {}
        for r in case_rows:
            by_m.setdefault(r["method"], []).append(r)
        init_vals = [r["cos_init"] for r in by_m["Direct_WLS"]]
        parts = [f"{case['name']:22s} | init={np.mean(init_vals):.3f}"]
        for mname in ("ADP_LSMR", "Direct_WLS"):
            rs = by_m[mname]
            best_m = np.mean([r["cos_best"] for r in rs])
            best_s = np.std([r["cos_best"] for r in rs])
            last_m = np.mean([r["cos_last"] for r in rs])
            tm = np.mean([r["time_s"] for r in rs])
            parts.append(f"{mname}: best={best_m:.3f}±{best_s:.3f} (last={last_m:.3f}, {tm:.2f}s)")
        print(" | ".join(parts), flush=True)

    print("\n=== MULTI-INDEX BENCHMARKS (lower D is better) ===")
    for case in cfg["multi_index"]["cases"]:
        case_rows = run_multi_case(case, seeds, n, sigma_x, cfg["multi_index"])
        all_rows.extend(case_rows)
        by_m = {}
        for r in case_rows:
            by_m.setdefault(r["method"], []).append(r)
        init_vals = [r["dist_init"] for r in by_m["Direct_WLS"] if r.get("error") is None]
        parts = [f"{case['name']:18s} | init={np.mean(init_vals):.3f}"]
        for mname in ("ADP_LSMR", "ADP_Grassmann", "Direct_WLS", "LOO1_WLS"):
            rs = [r for r in by_m[mname] if r.get("error") is None]
            if not rs:
                parts.append(f"{mname}: FAILED")
                continue
            best_m = np.mean([r["dist_best"] for r in rs])
            best_s = np.std([r["dist_best"] for r in rs])
            last_m = np.mean([r["dist_last"] for r in rs])
            tm = np.mean([r["time_s"] for r in rs])
            parts.append(f"{mname}: D={best_m:.3f}±{best_s:.3f} (last={last_m:.3f}, {tm:.2f}s)")
        print(" | ".join(parts), flush=True)

    payload = {
        "git_sha": _git_sha(),
        "config": cfg,
        "rows": all_rows,
    }
    out_file = OUT_DIR / "results.json"
    out_file.write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(f"\nSaved {len(all_rows)} runs to {out_file}")


if __name__ == "__main__":
    main()
