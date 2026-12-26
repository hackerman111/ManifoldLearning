"""Step 0 verification: exact gradient check, solver equivalence, and Theorem 2.1 noise-saddle test."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from ADP.core.ADP_Config import epanechnikov  # noqa: E402
from ADP.engine.common.calculus import calculate_alpha_k, generate_isotropic_proj  # noqa: E402
from ADP.engine.common.weights import calculate_multi_weight  # noqa: E402
from ADP.engine.multi_index.ADP_multi_index_engine import subspace_distance  # noqa: E402
from ADP.solver.grassman import solve as solve_grassman  # noqa: E402
from u_stat_solver import (  # noqa: E402
    _polar_retract,
    _val_and_grad,
    build_ustat_statistics,
    solve_ustat_grassmann,
)


def check_gradient_and_equivalence() -> None:
    rng = np.random.default_rng(42)
    n, d, m, J, p = 200, 10, 3, 40, 12
    X = rng.standard_normal((n, d))
    B_true = np.eye(d, m)
    Y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.35 * np.tanh(X[:, 2]) + 0.3 * rng.standard_normal(n)
    centers = X[:J]
    dist2 = np.sum((centers[:, None, :] - X[None, :, :]) ** 2, axis=2)
    h = 3.5
    W = epanechnikov(dist2 / (h * h))
    # Guarantee positive mass
    assert np.all(W.sum(axis=1) > 0)
    dirs = generate_isotropic_proj(rng, J, p, d)

    # 1. Finite-difference gradient check for all modes
    Y0, _ = np.linalg.qr(rng.standard_normal((d, m)))
    Xi = rng.standard_normal((d, m))
    Xi = Xi - Y0 @ (Y0.T @ Xi)
    Xi /= np.linalg.norm(Xi)
    eps = 1e-6

    for mode in ("standard", "hollow_kappa", "hollow_raw", "split_k"):
        stats, payload = build_ustat_statistics(
            X, Y, W, dirs, mode=mode, n_folds=2, fold_seed=7, normalized=True
        )
        val0, grad0 = _val_and_grad(Y0, stats.U, payload.S_mat, stats.mass, local_ridge=1e-6)
        vp, _ = _val_and_grad(
            _polar_retract(Y0, eps * Xi), stats.U, payload.S_mat, stats.mass, local_ridge=1e-6
        )
        vm, _ = _val_and_grad(
            _polar_retract(Y0, -eps * Xi), stats.U, payload.S_mat, stats.mass, local_ridge=1e-6
        )
        fd = (vp - vm) / (2 * eps)
        an = float(np.sum(grad0 * Xi))
        rel_err = abs(fd - an) / max(abs(an), 1e-12)
        print(f"[GRAD CHECK] mode={mode:12s}: analytic={an:+.8e} fd={fd:+.8e} rel_err={rel_err:.2e}")
        assert rel_err < 1e-7, f"Gradient mismatch for {mode}: {rel_err}"

    # 2. Equivalence with ADP.solver.grassman.solve on mode="standard" near B_true
    Y_near, _ = np.linalg.qr(B_true + 0.15 * rng.standard_normal((d, m)))
    stats_std, payload_std = build_ustat_statistics(
        X, Y, W, dirs, mode="standard", normalized=True
    )
    res_ref = solve_grassman(
        Y_near.T, stats_std.U, stats_std.I, mass=stats_std.mass, max_steps=60, tol=1e-9
    )
    res_new = solve_ustat_grassmann(
        Y_near.T,
        stats_std.U,
        stats_std.I,
        payload_std.S_mat,
        mass=stats_std.mass,
        local_ridge=0.0,
        max_iter=150,
        tol=1e-9,
    )
    const = float(np.sum(stats_std.mass * np.sum(stats_std.I**2, axis=1)))
    val_ref, _ = _val_and_grad(
        res_ref.index.T, stats_std.U, payload_std.S_mat, stats_std.mass, 0.0
    )
    obj_ref = const + val_ref
    obj_new = const + float(res_new.diagnostics["final_objective"])
    dist = subspace_distance(res_ref.index.T, res_new.index.T)
    print(
        f"[EQUIV CHECK] ref_obj={obj_ref:.10f} new_obj={obj_new:.10f} "
        f"diff={abs(obj_ref - obj_new):.2e} subspace_dist={dist:.2e}"
    )
    assert obj_new <= obj_ref + 1e-6 and abs(obj_ref - obj_new) < 1e-4
    assert dist < 2e-3


def test_noise_saddle_theorem_2_1() -> None:
    """Direct Monte Carlo test of Theorem 2.1 noise saddle under strong anisotropy."""
    print("\n=== Direct Noise-Saddle Test (Theorem 2.1, anisotropic window h=0.6, N_loc=30) ===")
    n, d, m, J, p = 1000, 25, 3, 250, 12
    sigma = 0.3
    N_loc = 30
    h = 1.15
    B_star = np.eye(d, m)
    u_perp = np.zeros(d)
    u_perp[m] = 1.0  # first orthogonal direction

    thetas = np.linspace(0.0, np.pi / 2.0, 7)
    modes = ["standard", "hollow_kappa", "hollow_raw", "split_2", "split_5"]

    for link_name in ("linear_weak", "curved_imbal"):
        print(f"\n--- Link: {link_name} (30 MC trials) ---")
        diffs = {md: np.zeros((30, len(thetas))) for md in modes}
        opt_capture = {md: [] for md in modes}
        opt_edr = {md: [] for md in modes}
        alphas = []

        for trial in range(30):
            rng = np.random.default_rng(1000 + trial)
            X = rng.standard_normal((n, d))
            if link_name == "linear_weak":
                f = X[:, 0] + X[:, 1] + 0.25 * X[:, 2]
            else:
                f = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.35 * np.tanh(X[:, 2])
            Y = f + sigma * rng.standard_normal(n)
            centers = X[:J]
            dist2 = np.sum((centers[:, None, :] - X[None, :, :]) ** 2, axis=2)

            # Build strongly anisotropic window aligned with B_star (ell = [1, 1, 1], h = 1.15)
            eig = np.ones(m)
            alpha = calculate_alpha_k(
                X, centers, B_star, eig, h, N_loc, epanechnikov, distance2=dist2
            )
            assert alpha is not None
            alphas.append(float(alpha))
            W = np.empty((J, n), dtype=float)
            for start, blk in calculate_multi_weight(
                X, centers, B_star, eig, h, alpha, epanechnikov, distance2=dist2
            ):
                W[start : start + blk.shape[0]] = blk
            dirs = generate_isotropic_proj(rng, J, p, d)

            for md in modes:
                if md == "split_2":
                    stats, payload = build_ustat_statistics(
                        X, Y, W, dirs, mode="split_k", n_folds=2, fold_seed=trial, normalized=True
                    )
                elif md == "split_5":
                    stats, payload = build_ustat_statistics(
                        X, Y, W, dirs, mode="split_k", n_folds=5, fold_seed=trial, normalized=True
                    )
                else:
                    stats, payload = build_ustat_statistics(
                        X, Y, W, dirs, mode=md, normalized=True
                    )

                # Evaluate J(Y(theta)) - J(B_star) along rotation of weak axis into u_perp
                v0, _ = _val_and_grad(B_star, stats.U, payload.S_mat, stats.mass, 0.0)
                for ti, th in enumerate(thetas):
                    Y_th = B_star.copy()
                    Y_th[:, 2] = np.cos(th) * B_star[:, 2] + np.sin(th) * u_perp
                    vt, _ = _val_and_grad(Y_th, stats.U, payload.S_mat, stats.mass, 0.0)
                    diffs[md][trial, ti] = vt - v0

                # 1-step optimization starting AT B_star: does it stay at B_star or escape?
                res = solve_ustat_grassmann(
                    B_star.T,
                    stats.U,
                    stats.I,
                    payload.S_mat,
                    mass=stats.mass,
                    max_iter=35,
                    tol=1e-6,
                )
                B_hat = res.index.T
                a3 = float(np.linalg.norm(B_hat.T @ B_star[:, 2]))
                edr = subspace_distance(B_hat, B_star)
                opt_capture[md].append(a3)
                opt_edr[md].append(edr)

        print(f"Mean alpha = {np.mean(alphas):.4f} (h/alpha = {h / np.mean(alphas):.2f})")
        print("Mean [J(Y(theta)) - J(B_star)] (NEGATIVE => B_star is an UNSTABLE SADDLE!):")
        hdr = "mode         | " + " ".join(f"th={t:.2f}" for t in thetas[1:]) + " | 1-step A3 (from B*) | 1-step EDR"
        print(hdr)
        print("-" * len(hdr))
        for md in modes:
            vals = diffs[md].mean(axis=0)[1:]
            vals_str = " ".join(f"{v:+8.2f}" for v in vals)
            print(
                f"{md:12s} | {vals_str} | "
                f"{np.mean(opt_capture[md]):.3f} +/- {np.std(opt_capture[md]):.3f}    | "
                f"{np.mean(opt_edr[md]):.3f} +/- {np.std(opt_edr[md]):.3f}"
            )


if __name__ == "__main__":
    check_gradient_and_equivalence()
    test_noise_saddle_theorem_2_1()
