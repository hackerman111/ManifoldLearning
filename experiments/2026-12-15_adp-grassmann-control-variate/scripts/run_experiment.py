"""Benchmark and weak-axis dissection for Orthogonal Mixture Control-Variate ADP_Grassmann."""

from __future__ import annotations

import json
import math
import subprocess
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np

from ADP.core.ADP_Config import ADP_Config, epanechnikov
from ADP.core.ADP_Solver import ADP_solver
from ADP.core.control_variate import ControlVariateConfig
from ADP.core.multi.ADP_multi_index import ADP_multi_index
from ADP.engine.common.control_variate import calculate_control_variate_statistics
from ADP.engine.common.index_fit import fit_index
from ADP.engine.common.logger import IndexProfiler
from ADP.engine.multi_index.ADP_multi_index_engine import subspace_distance
from ADP.solver.grassman import solve as solve_grassman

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


def gaussian_kernel(value: np.ndarray) -> np.ndarray:
    """Gaussian kernel K(u) = exp(-u/2) on squared Mahalanobis distance u = ||A dx||^2."""
    return np.exp(-0.5 * np.asarray(value, dtype=float))


def _generate_design(
    rng: np.random.Generator, n: int, d: int, sigma_x: float, tau: float
) -> np.ndarray:
    """Design from multiindex.tex eq. (485): X_i = sigma_X (tau xi_0 + (1 - tau) xi_i)."""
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
        # Same population gradient energies on axes 1 & 2 as sin(z1) and 0.5 z2^2,
        # but ZERO curvature on strong axes!
        c1 = math.sqrt(0.5 * (1.0 + math.exp(-2.0)))  # sqrt(E[cos^2(Z)])
        c2 = 1.0  # sqrt(E[Z^2]) for d/dz(0.5 z^2) = z
        return c1 * Z[:, 0] + c2 * Z[:, 1] + 0.35 * np.tanh(Z[:, 2])
    raise ValueError(f"unknown link function: {fn}")


def _axis_capture(basis: np.ndarray, b_true: np.ndarray) -> float:
    """Alignment A_a = ||P_hat b_{a,*}||_2 in [0, 1] (higher is better)."""
    # basis has shape (d, m) with orthonormal columns.
    proj = basis.T @ b_true
    return float(min(1.0, np.linalg.norm(proj)))


def _run_model(
    X: np.ndarray,
    Y: np.ndarray,
    m: int,
    cfg: ADP_Config,
    solver: ADP_solver,
    *,
    oracle_g: np.ndarray | None = None,
    oracle_basis: np.ndarray | None = None,
) -> tuple[np.ndarray, np.ndarray, list[dict[str, Any]], int, float]:
    """Run ADP_Grassmann (standard, CV, or OracleCV) and return metrics inputs."""
    t0 = time.perf_counter()
    if oracle_g is None:
        model = ADP_multi_index(m, cfg, solver=solver).fit(X, Y)
        elapsed = time.perf_counter() - t0
        return (
            model.result_.beta_init,
            model.basis_,
            list(model.trace_),
            int(model.effective_parameters_["selected_iteration"]),
            elapsed,
        )

    assert oracle_basis is not None
    cv_diag_log: list[dict[str, float]] = []

    def _oracle_stats(
        tr_X: np.ndarray,
        tr_Y: np.ndarray,
        weights: Any,
        directions: np.ndarray,
        *,
        batch_size: int = 32,
        normalized: bool = False,
    ):
        stats, diag = calculate_control_variate_statistics(
            tr_X,
            tr_Y,
            oracle_g,
            oracle_basis,
            weights,
            directions,
            batch_size=batch_size,
            normalized=normalized,
            local_ridge=1e-6,
            eta_mode="auto",
            eta=1.0,
            oof_r2=1.0,
        )
        cv_diag_log.append(
            {"eta_used": diag.eta_used, "var_ratio": diag.var_ratio, "oof_r2": 1.0}
        )
        return stats

    def _solve_hpao(index: np.ndarray, statistics: Any, **metric_context: object):
        return solver.fit_current(
            statistics,
            index,
            normalized=cfg.estimator == "new",
            lambda_prox=cfg.lambda_penalty,
            **metric_context,
        )

    profiler = IndexProfiler()
    fitted = fit_index(
        X,
        Y,
        config=cfg,
        mode="multi",
        index_dim=m,
        profiler=profiler,
        solve=_solve_hpao,
        statistics_function=_oracle_stats,
        trace_indices=True,
    )
    elapsed = time.perf_counter() - t0
    trace = list(fitted.metadata["trace"])  # type: ignore[arg-type]
    for row, diag in zip(trace, cv_diag_log, strict=False):
        row["control_variate"] = diag
    return (
        fitted.initial_index.T,
        fitted.index.T,
        trace,
        int(fitted.metadata["selected_iteration"]),  # type: ignore[arg-type]
        elapsed,
    )


def _record_row(
    *,
    suite: str,
    case_name: str,
    fn: str,
    d: int,
    m: int,
    sigma: float,
    tau: float,
    seed: int,
    method: str,
    B_true: np.ndarray,
    beta_init: np.ndarray,
    basis_sel: np.ndarray,
    trace: list[dict[str, Any]],
    selected_k: int,
    elapsed: float,
) -> dict[str, Any]:
    dist_init = subspace_distance(beta_init, B_true)
    dist_sel = subspace_distance(basis_sel, B_true)
    dists_k = [subspace_distance(row["basis"], B_true) for row in trace]
    best_k_oracle = int(np.argmin(dists_k))
    dist_best_k = float(dists_k[best_k_oracle])
    dist_last = float(dists_k[-1])

    row: dict[str, Any] = {
        "suite": suite,
        "case": case_name,
        "fn": fn,
        "d": d,
        "m": m,
        "sigma": sigma,
        "tau": tau,
        "seed": seed,
        "method": method,
        "dist_init": dist_init,
        "dist_sel": dist_sel,
        "dist_best_k": dist_best_k,
        "dist_last": dist_last,
        "selected_k": selected_k,
        "oracle_k": best_k_oracle,
        "steps": len(trace),
        "time_s": elapsed,
    }
    if m == 3:
        b3 = B_true[:, 2]
        a3_init = _axis_capture(beta_init, b3)
        a3_sel = _axis_capture(basis_sel, b3)
        a3_k = [_axis_capture(r["basis"], b3) for r in trace]
        row["a3_init"] = a3_init
        row["a3_sel"] = a3_sel
        row["a3_at_oracle_k"] = float(a3_k[best_k_oracle])
        row["a3_max_k"] = float(max(a3_k))
        row["a3_last"] = float(a3_k[-1])

    cv_rows = [r["control_variate"] for r in trace if "control_variate" in r]
    if cv_rows:
        row["mean_eta"] = float(np.mean([c["eta_used"] for c in cv_rows]))
        row["mean_var_ratio"] = float(np.mean([c["var_ratio"] for c in cv_rows]))
        row["mean_oof_r2"] = float(np.mean([c["oof_r2"] for c in cv_rows]))
    return row


def run_suite_a(cfg_json: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = int(cfg_json["n"])
    sigma_x = float(cfg_json["sigma_x"])
    common_json = cfg_json["common"]
    sa = cfg_json["suite_a_weak_axis"]
    cv_cfg = ControlVariateConfig(
        **{
            **cfg_json["control_variate"],
            "ridge_grid": tuple(cfg_json["control_variate"]["ridge_grid"]),
        }
    )
    solver = ADP_solver(
        solve_grassman,
        max_steps=int(common_json["grassmann_max_steps"]),
        tol=float(common_json["grassmann_tol"]),
    )

    d, m = int(sa["d"]), int(sa["m"])
    a_step = 2.0 ** (1.0 / m)

    def make_cfg(
        seed: int,
        *,
        n_loc: int,
        h_min: float,
        kernel: Any = epanechnikov,
        use_cv: bool = False,
    ) -> ADP_Config:
        return ADP_Config(
            seed=40_000 + seed,
            N_loc=n_loc,
            N_lin=d + 3 * n_loc,
            N_J=int(common_json["N_J"]),
            N_phi=int(sa["N_phi"]),
            lambda_penalty=float(common_json["lambda_penalty"]),
            center_displacement=float(common_json["center_displacement"]),
            a=a_step,
            h_min=h_min,
            kernel=kernel,
            select_step="best",
            estimator="new",
            control_variate=cv_cfg if use_cv else None,
        )

    # A1: Main noisy MI3-imbal-d25 (10 seeds)
    for seed in sa["seeds"]:
        rng = np.random.default_rng(30_000 + seed)
        X = _generate_design(rng, n, d, sigma_x, float(sa["tau"]))
        B_true, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
        f_true = _eval_link("imbal3", X @ B_true)
        Y = f_true + float(sa["sigma"]) * rng.standard_normal(n)

        arms = [
            ("ADP_Grassmann", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"]), None),
            ("ADP_Grassmann_CV", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"], use_cv=True), None),
            ("ADP_Grassmann_Wide", make_cfg(seed, n_loc=sa["wide_N_loc"], h_min=sa["wide_h_min"]), None),
            ("ADP_Grassmann_CV_Wide", make_cfg(seed, n_loc=sa["wide_N_loc"], h_min=sa["wide_h_min"], use_cv=True), None),
            ("ADP_Grassmann_OracleCV", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"]), f_true),
            ("ADP_Grassmann_OracleCV_Wide", make_cfg(seed, n_loc=sa["wide_N_loc"], h_min=sa["wide_h_min"]), f_true),
            ("ADP_Grassmann_Gauss", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"], kernel=gaussian_kernel), None),
            ("ADP_Grassmann_Gauss_CV", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"], kernel=gaussian_kernel, use_cv=True), None),
            ("ADP_Grassmann_Gauss_OracleCV", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"], kernel=gaussian_kernel), f_true),
        ]
        for method_name, cfg, oracle_g in arms:
            beta_init, basis_sel, trace, sel_k, elapsed = _run_model(
                X, Y, m, cfg, solver, oracle_g=oracle_g, oracle_basis=B_true
            )
            rows.append(
                _record_row(
                    suite="A1_imbal3_noisy",
                    case_name="MI3-imbal-d25-s03",
                    fn="imbal3",
                    d=d,
                    m=m,
                    sigma=float(sa["sigma"]),
                    tau=float(sa["tau"]),
                    seed=seed,
                    method=method_name,
                    B_true=B_true,
                    beta_init=beta_init,
                    basis_sel=basis_sel,
                    trace=trace,
                    selected_k=sel_k,
                    elapsed=elapsed,
                )
            )
        print(f"  [Suite A1] seed {seed} done", flush=True)

    # A2: Noiseless MI3-imbal-d25 (5 seeds) -> isolates pure curvature error!
    for seed in sa["noiseless_seeds"]:
        rng = np.random.default_rng(30_000 + seed)
        X = _generate_design(rng, n, d, sigma_x, float(sa["tau"]))
        B_true, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
        f_true = _eval_link("imbal3", X @ B_true)
        Y = f_true.copy()

        for method_name, cfg, oracle_g in [
            ("ADP_Grassmann", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"]), None),
            ("ADP_Grassmann_CV", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"], use_cv=True), None),
            ("ADP_Grassmann_OracleCV", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"]), f_true),
        ]:
            beta_init, basis_sel, trace, sel_k, elapsed = _run_model(
                X, Y, m, cfg, solver, oracle_g=oracle_g, oracle_basis=B_true
            )
            rows.append(
                _record_row(
                    suite="A2_imbal3_noiseless",
                    case_name="MI3-imbal-d25-s00",
                    fn="imbal3",
                    d=d,
                    m=m,
                    sigma=0.0,
                    tau=float(sa["tau"]),
                    seed=seed,
                    method=method_name,
                    B_true=B_true,
                    beta_init=beta_init,
                    basis_sel=basis_sel,
                    trace=trace,
                    selected_k=sel_k,
                    elapsed=elapsed,
                )
            )
    print("  [Suite A2] noiseless done", flush=True)

    # A3: Linear-strong-axes matched-energy control (10 seeds, sigma=0.3) -> isolates pure eps noise!
    for seed in sa["seeds"]:
        rng = np.random.default_rng(30_000 + seed)
        X = _generate_design(rng, n, d, sigma_x, float(sa["tau"]))
        B_true, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
        f_true = _eval_link("imbal3_lin_strong", X @ B_true)
        Y = f_true + float(sa["sigma"]) * rng.standard_normal(n)

        for method_name, cfg in [
            ("ADP_Grassmann", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"])),
            ("ADP_Grassmann_CV", make_cfg(seed, n_loc=sa["N_loc"], h_min=sa["h_min"], use_cv=True)),
        ]:
            beta_init, basis_sel, trace, sel_k, elapsed = _run_model(X, Y, m, cfg, solver)
            rows.append(
                _record_row(
                    suite="A3_lin_strong_control",
                    case_name="MI3-linstrong-d25-s03",
                    fn="imbal3_lin_strong",
                    d=d,
                    m=m,
                    sigma=float(sa["sigma"]),
                    tau=float(sa["tau"]),
                    seed=seed,
                    method=method_name,
                    B_true=B_true,
                    beta_init=beta_init,
                    basis_sel=basis_sel,
                    trace=trace,
                    selected_k=sel_k,
                    elapsed=elapsed,
                )
            )
    print("  [Suite A3] linear-strong control done", flush=True)
    return rows


def run_suite_b(cfg_json: dict[str, Any]) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    n = int(cfg_json["n"])
    sigma_x = float(cfg_json["sigma_x"])
    common_json = cfg_json["common"]
    sb = cfg_json["suite_b_multi_index"]
    cv_cfg = ControlVariateConfig(
        **{
            **cfg_json["control_variate"],
            "ridge_grid": tuple(cfg_json["control_variate"]["ridge_grid"]),
        }
    )
    solver = ADP_solver(
        solve_grassman,
        max_steps=int(common_json["grassmann_max_steps"]),
        tol=float(common_json["grassmann_tol"]),
    )
    h_min = 3.0 * sigma_x / math.sqrt(n)

    for case in sb["cases"]:
        d, m = int(case["d"]), int(case["m"])
        fn = str(case["fn"])
        sigma = float(case["sigma"])
        tau = float(case["tau"])
        n_loc = int(sb["N_loc"])
        n_phi = int(sb["N_phi"])
        a_step = 2.0 ** (1.0 / m)

        for seed in sb["seeds"]:
            rng = np.random.default_rng(30_000 + seed)
            X = _generate_design(rng, n, d, sigma_x, tau)
            B_true, _ = np.linalg.qr(rng.standard_normal((d, m)), mode="reduced")
            f_true = _eval_link(fn, X @ B_true)
            Y = f_true + sigma * rng.standard_normal(n)

            base_kwargs = dict(
                seed=40_000 + seed,
                N_loc=n_loc,
                N_lin=d + 3 * n_loc,
                N_J=int(common_json["N_J"]),
                N_phi=n_phi,
                lambda_penalty=float(common_json["lambda_penalty"]),
                center_displacement=float(common_json["center_displacement"]),
                a=a_step,
                h_min=h_min,
                select_step="best",
                estimator="new",
            )
            for method_name, use_cv, oracle_g in [
                ("ADP_Grassmann", False, None),
                ("ADP_Grassmann_CV", True, None),
                ("ADP_Grassmann_OracleCV", False, f_true),
            ]:
                cfg = ADP_Config(
                    **base_kwargs,
                    control_variate=cv_cfg if use_cv else None,
                )
                beta_init, basis_sel, trace, sel_k, elapsed = _run_model(
                    X, Y, m, cfg, solver, oracle_g=oracle_g, oracle_basis=B_true
                )
                rows.append(
                    _record_row(
                        suite="B_multi_index",
                        case_name=case["name"],
                        fn=fn,
                        d=d,
                        m=m,
                        sigma=sigma,
                        tau=tau,
                        seed=seed,
                        method=method_name,
                        B_true=B_true,
                        beta_init=beta_init,
                        basis_sel=basis_sel,
                        trace=trace,
                        selected_k=sel_k,
                        elapsed=elapsed,
                    )
                )
        print(f"  [Suite B] {case['name']} done", flush=True)
    return rows


def _summarize(rows: list[dict[str, Any]]) -> dict[str, Any]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for r in rows:
        grouped[(r["suite"], r["case"], r["method"])].append(r)

    summary: dict[str, Any] = {}
    for (suite, case, method), grp in sorted(grouped.items()):
        key = f"{suite}::{case}::{method}"
        entry: dict[str, Any] = {
            "suite": suite,
            "case": case,
            "method": method,
            "n_seeds": len(grp),
            "dist_init_mean": float(np.mean([g["dist_init"] for g in grp])),
            "dist_sel_mean": float(np.mean([g["dist_sel"] for g in grp])),
            "dist_sel_std": float(np.std([g["dist_sel"] for g in grp])),
            "dist_best_k_mean": float(np.mean([g["dist_best_k"] for g in grp])),
            "dist_best_k_std": float(np.std([g["dist_best_k"] for g in grp])),
            "dist_last_mean": float(np.mean([g["dist_last"] for g in grp])),
            "time_s_mean": float(np.mean([g["time_s"] for g in grp])),
        }
        if "a3_sel" in grp[0]:
            entry["a3_init_mean"] = float(np.mean([g["a3_init"] for g in grp]))
            entry["a3_sel_mean"] = float(np.mean([g["a3_sel"] for g in grp]))
            entry["a3_sel_std"] = float(np.std([g["a3_sel"] for g in grp]))
            entry["a3_at_oracle_k_mean"] = float(
                np.mean([g["a3_at_oracle_k"] for g in grp])
            )
            entry["a3_max_k_mean"] = float(np.mean([g["a3_max_k"] for g in grp]))
            entry["a3_last_mean"] = float(np.mean([g["a3_last"] for g in grp]))
        if "mean_eta" in grp[0]:
            entry["mean_eta"] = float(np.mean([g["mean_eta"] for g in grp]))
            entry["mean_var_ratio"] = float(np.mean([g["mean_var_ratio"] for g in grp]))
            entry["mean_oof_r2"] = float(np.mean([g["mean_oof_r2"] for g in grp]))
        summary[key] = entry
    return summary


def main() -> None:
    cfg_json = json.loads(CONFIG_PATH.read_text(encoding="utf-8"))
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    t_start = time.perf_counter()

    print("Running Suite A (Weak-Axis Dissection on MI3-imbal-d25)...", flush=True)
    rows_a = run_suite_a(cfg_json)
    print("Running Suite B (Multi-Index MI2 Benchmarks)...", flush=True)
    rows_b = run_suite_b(cfg_json)

    all_rows = rows_a + rows_b
    summary = _summarize(all_rows)
    payload = {
        "git_sha": _git_sha(),
        "total_time_s": time.perf_counter() - t_start,
        "summary": summary,
        "rows": all_rows,
    }
    out_path = OUT_DIR / "results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    print("\n=== SUMMARY ===")
    for entry in summary.values():
        a3_str = ""
        if "a3_sel_mean" in entry:
            a3_str = (
                f" | A3_sel={entry['a3_sel_mean']:.3f}±{entry['a3_sel_std']:.3f}"
                f" A3_ok={entry['a3_at_oracle_k_mean']:.3f}"
                f" A3_max={entry['a3_max_k_mean']:.3f}"
            )
        cv_str = ""
        if "mean_eta" in entry:
            cv_str = (
                f" | eta={entry['mean_eta']:.2f} vr={entry['mean_var_ratio']:.2f}"
                f" r2={entry['mean_oof_r2']:.2f}"
            )
        print(
            f"{entry['case']:22s} | {entry['method']:28s} | "
            f"D_sel={entry['dist_sel_mean']:.3f}±{entry['dist_sel_std']:.3f} "
            f"D_ok={entry['dist_best_k_mean']:.3f}{a3_str}{cv_str} "
            f"({entry['time_s_mean']:.2f}s)"
        )
    print(f"\nSaved to {out_path} in {payload['total_time_s']:.1f}s")


if __name__ == "__main__":
    main()
