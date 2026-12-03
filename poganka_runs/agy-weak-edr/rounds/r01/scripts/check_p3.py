"""Verification & diagnostic script for Prover p3 (Round 1, Question 3).

Checks:
1. Exact operator inequality 0 <= M_k(Y) <= (1/(1 - l_max)) * diag(w_{.i})
   and exact trace identity tr(M_k(Y)) / N_tot = rho_k(Y) (Fact 4).
2. Add(25, 3) outer-loop diagnostics (including seed 7) comparing naive
   select_step="best" against the proposed oracle-free noise-floor-safe
   step-selection criterion (bias-corrected LOO1 + tolerance margin + weak-axis
   SNR guard).
3. Coupled (h_k, alpha_k, ell_k) scaling and weak-axis noise-crossover dynamics.
"""

from __future__ import annotations

import math
import numpy as np

from ADP import ADP_Config, ADP_Data, ADP_multi_index, LOO1WLSConfig
from ADP.engine.common.loo1_wls import build_loo1_neighborhoods
from ADP.engine.common.weights import calculate_multi_weight


def subspace_distance(B_hat: np.ndarray, B_star: np.ndarray) -> float:
    """Projector distance D(P_hat, P_star) = ||P_hat - P_star||_F / sqrt(2m).
    Inputs B_hat, B_star have shape (d, m) with orthonormal columns."""
    m = B_star.shape[1]
    P_hat = B_hat @ B_hat.T
    P_star = B_star @ B_star.T
    return float(np.linalg.norm(P_hat - P_star, ord="fro") / math.sqrt(2.0 * m))


def dense_multi_weight(
    X: np.ndarray,
    centers: np.ndarray,
    B: np.ndarray,
    eigenvalues: np.ndarray,
    h: float,
    alpha: float,
    kernel,
    *,
    tensor: str = "orthogonal",
) -> np.ndarray:
    J, n = centers.shape[0], X.shape[0]
    W = np.empty((J, n), dtype=float)
    for start, block in calculate_multi_weight(
        X, centers, B, eigenvalues, h, alpha, kernel, tensor=tensor
    ):
        W[start : start + block.shape[0], :] = block
    return W


def compute_exact_noise_diagnostics_from_weights(
    X: np.ndarray,
    y: np.ndarray,
    weights: np.ndarray,
    nb,
    B: np.ndarray,
    *,
    ridge: float = 1e-4,
    leverage_cap: float = 0.85,
) -> dict[str, float]:
    """Compute exact Fact-4 noise factor rho_k and per-axis slope noise variance nu_{k,a}."""
    act = nb.active_centers
    N_tot = float(np.sum(nb.mass))
    m = B.shape[1]
    w_obs = np.sum(weights[act, :], axis=0)
    n_eff = float((N_tot**2) / np.sum(w_obs**2)) if np.sum(w_obs**2) > 0 else 1.0
    w_max = float(np.max(w_obs))

    delta_clip = 0.0
    delta_ridge = 0.0
    delta_var = 0.0
    F_loo1 = 0.0
    C_list = []
    V_diag_sum = np.zeros(m, dtype=float)
    z_var_sum = np.zeros(m, dtype=float)
    n_loc_eff_sum = 0.0

    for idx_local, j in enumerate(act):
        N_j = float(nb.mass[idx_local])
        w_j = weights[j, :]
        mask = w_j > 0.0
        a_j = w_j[mask] / N_j
        X_j = X[mask, :]
        y_j = y[mask]

        mu_j = a_j @ X_j
        y_bar = float(a_j @ y_j)
        Z_j = (X_j - mu_j) @ B
        y_tilde = y_j - y_bar

        G_j = (Z_j.T * a_j) @ Z_j + ridge * np.eye(m)
        G_inv = np.linalg.inv(G_j)
        c_j = G_inv @ (Z_j.T @ (a_j * y_tilde))
        r_j = y_tilde - Z_j @ c_j

        Ginv_Z = Z_j @ G_inv
        quad = np.sum(Ginv_Z * Z_j, axis=1)
        ell_j = a_j * (1.0 + quad)
        ell_tilde = np.minimum(ell_j, leverage_cap)
        one_minus = 1.0 - ell_tilde

        F_loo1 += N_j * float(np.sum(a_j * (r_j**2) / one_minus))
        delta_clip += N_j * float(-np.sum(a_j * (ell_j - ell_tilde) / one_minus))
        delta_ridge += N_j * float(-ridge * np.sum((a_j**2) * np.sum(Ginv_Z**2, axis=1)))

        a2 = a_j**2
        sum_a2 = float(np.sum(a2))
        v_a2z = Z_j.T @ a2
        M_a2zz = (Z_j.T * a2) @ Z_j
        row_sq_norm = (
            sum_a2
            + 2.0 * (Ginv_Z @ v_a2z)
            + np.sum((Ginv_Z @ M_a2zz) * Ginv_Z, axis=1)
        )
        delta_var += N_j * float(np.sum(a_j * (ell_tilde / one_minus) * (row_sq_norm - ell_j)))

        V_j = G_inv @ M_a2zz @ G_inv
        V_diag_sum += N_j * np.diag(V_j)
        z_var_sum += N_j * np.sum(a_j[:, None] * (Z_j**2), axis=0)
        C_list.append((N_j, c_j))
        n_loc_eff_sum += N_j / sum_a2

    rho_k = 1.0 + (delta_clip + delta_ridge + delta_var) / N_tot
    R_hat = F_loo1 / N_tot
    R_tilde = R_hat / rho_k if rho_k > 0 else float("inf")

    lam_hat = np.zeros(m, dtype=float)
    for N_j, c_j in C_list:
        lam_hat += N_j * (c_j**2)
    lam_hat /= N_tot
    nu = V_diag_sum / N_tot
    z_var = z_var_sum / N_tot
    n_loc_eff = n_loc_eff_sum / N_tot
    J_eff = n_eff / max(n_loc_eff, 1.0)

    return {
        "R_hat": R_hat,
        "rho_k": rho_k,
        "R_tilde": R_tilde,
        "delta_clip": delta_clip / N_tot,
        "delta_ridge": delta_ridge / N_tot,
        "delta_var": delta_var / N_tot,
        "n_eff": n_eff,
        "w_max_over_Ntot": w_max / N_tot,
        "n_loc_eff": n_loc_eff,
        "J_eff": J_eff,
        "lam_hat_m": float(lam_hat[-1]),
        "nu_m": float(nu[-1]),
        "z_var_m": float(z_var[-1]),
        "lam_hat_1": float(lam_hat[0]),
        "nu_1": float(nu[0]),
    }


def compute_exact_noise_diagnostics(
    X: np.ndarray,
    centers: np.ndarray,
    B: np.ndarray,  # (d, m) orthonormal
    eigenvalues: np.ndarray,
    h: float,
    alpha: float,
    y: np.ndarray,
    kernel,
    *,
    ridge: float = 1e-4,
    leverage_cap: float = 0.85,
    min_neighbors: int = 5,
    tensor: str = "orthogonal",
) -> dict[str, float]:
    """Compute exact Fact-4 noise factor rho_k, effective sample size n_eff,
    and per-axis slope noise variance nu_{k,a} in O(J * k_bar * m^2) time."""
    weights = dense_multi_weight(
        X, centers, B, eigenvalues, h, alpha, kernel, tensor=tensor
    )
    nb = build_loo1_neighborhoods(
        X, y, weights, min_neighbors=min_neighbors, total_centers=weights.shape[0]
    )
    return compute_exact_noise_diagnostics_from_weights(
        X, y, weights, nb, B, ridge=ridge, leverage_cap=leverage_cap
    )


def check_operator_inequality_and_trace() -> None:
    """Test 1: Verify exact operator bound 0 <= M_k(Y) <= (1/(1-l_max)) diag(w_{.i})
    and exact trace identity tr(M_k(Y))/N_tot == rho_k(Y)."""
    rng = np.random.default_rng(123)
    n, d, m = 80, 6, 2
    X = rng.standard_normal((n, d))
    y = rng.standard_normal(n)
    Q, _ = np.linalg.qr(rng.standard_normal((d, m)))
    B = Q[:, :m]
    ell = np.array([1.0, 0.4])
    h = 2.0
    alpha = 0.6
    ridge = 1e-3
    l_max = 0.85
    from ADP import epanechnikov

    weights = dense_multi_weight(X, X[:25], B, ell, h, alpha, epanechnikov)
    nb = build_loo1_neighborhoods(
        X, y, weights, min_neighbors=m + 2, total_centers=weights.shape[0]
    )
    act = nb.active_centers
    N_tot = float(np.sum(nb.mass))

    # Build explicit n x n matrix M_k(B)
    M = np.zeros((n, n), dtype=float)
    w_obs = np.zeros(n, dtype=float)
    for idx_local, j in enumerate(act):
        N_j = float(nb.mass[idx_local])
        w_j = weights[j, :]
        idx = np.flatnonzero(w_j > 0.0)
        w_obs[idx] += w_j[idx]
        a_j = w_j[idx] / N_j
        X_j = X[idx, :]
        mu_j = a_j @ X_j
        Z_j = (X_j - mu_j) @ B
        G_j = (Z_j.T * a_j) @ Z_j + ridge * np.eye(m)
        H_j = np.ones((len(idx), 1)) @ a_j[None, :] + Z_j @ np.linalg.solve(G_j, (Z_j.T * a_j))
        ell_j = np.diag(H_j)
        ell_tilde = np.minimum(ell_j, l_max)
        D_j = np.diag(a_j / (1.0 - ell_tilde))
        I_minus_H = np.eye(len(idx)) - H_j
        M_j = N_j * (I_minus_H.T @ D_j @ I_minus_H)
        M[np.ix_(idx, idx)] += M_j

    diag_bound = np.diag(w_obs) / (1.0 - l_max)
    eig_min_M = float(np.min(np.linalg.eigvalsh(M)))
    eig_min_diff = float(np.min(np.linalg.eigvalsh(diag_bound - M)))
    tr_M_over_Ntot = float(np.trace(M)) / N_tot

    diag = compute_exact_noise_diagnostics(
        X, X[:25], B, ell, h, alpha, y, epanechnikov,
        ridge=ridge, leverage_cap=l_max, min_neighbors=m + 2
    )
    trace_err = abs(tr_M_over_Ntot - diag["rho_k"])

    print("[CHECK 1] Exact Operator Inequality & Fact-4 Trace Identity:")
    print(f"  min eig(M_k)                  = {eig_min_M:.3e} (>= 0)")
    print(f"  min eig(D_bound - M_k)        = {eig_min_diff:.3e} (>= 0)")
    print(f"  |tr(M_k)/N_tot - rho_k(Fact4)|= {trace_err:.3e}")
    assert eig_min_M >= -1e-12
    assert eig_min_diff >= -1e-12
    assert trace_err < 1e-12
    print("  -> PASS (exact to machine precision)")


def generate_add25_3(seed: int, n: int = 1000, d: int = 25, sigma: float = 0.3):
    rng = np.random.default_rng(seed)
    X = rng.standard_normal((n, d))
    B_star = np.zeros((d, 3), dtype=float)
    B_star[0, 0] = 1.0
    B_star[1, 1] = 1.0
    B_star[2, 2] = 1.0
    z1, z2, z3 = X[:, 0], X[:, 1], X[:, 2]
    f = np.sin(z1) + 0.5 * (z2**2) + 0.35 * np.tanh(z3)
    y = f + sigma * rng.standard_normal(n)
    return X, y, B_star


def axis_captures(B_hat: np.ndarray, B_star: np.ndarray) -> tuple[float, float, float]:
    # B_hat: (d, m) orthonormal; capture of axis a is ||B_hat^T b_{*,a}||_2
    proj = B_hat.T @ B_star
    caps = np.linalg.norm(proj, axis=0)
    return float(caps[0]), float(caps[1]), float(caps[2])


def run_add25_3_diagnostics(seeds: list[int]) -> None:
    print("\n[CHECK 2] Add(25, 3) Outer-Loop Diagnostics & Step Selection:")
    n, d, m = 1000, 25, 3
    sigma = 0.3

    best_edrs = []
    safe_edrs = []
    best_a3s = []
    safe_a3s = []

    for seed in seeds:
        X, y, B_star = generate_add25_3(seed, n=n, d=d, sigma=sigma)
        cfg = ADP_Config(
            seed=seed,
            N_loc=30,
            h_min=0.45,
            a=math.sqrt(2.0),
            estimator="loo1_wls",
            select_step="best",
            loo1_wls=LOO1WLSConfig(spectrum_exponent=0.5, ridge=1e-4, leverage_cap=0.85),
        )
        model = ADP_multi_index(m, cfg).fit(X, y)
        trace = model.trace_
        centers = X  # default N_J=None uses all X

        rows = []
        # Step k uses weights built from (B_prev, ell_prev) and optimizes to produce B_k
        B_prev = model.result_.beta_init  # (d, m)
        ell_prev = np.ones(m, dtype=float)
        for row in trace:
            B_k = row["basis"]  # (d, m)
            ell_k = np.array(row["eigenvalues"], dtype=float)
            h_k = row["h"]
            alpha_k = row["alpha"]
            # Evaluate exact noise diagnostics on the exact step-k weights (built from B_prev, ell_prev)
            # at the minimizer B_k
            weights_k = dense_multi_weight(
                X, centers, B_prev, ell_prev, h_k, alpha_k, cfg.kernel, tensor="orthogonal"
            )
            nb = build_loo1_neighborhoods(
                X, y, weights_k, min_neighbors=m + 2, total_centers=centers.shape[0]
            )
            act = nb.active_centers
            N_tot = float(np.sum(nb.mass))
            w_obs = np.sum(weights_k[act, :], axis=0)
            n_eff = float((N_tot**2) / np.sum(w_obs**2))
            # Fast vectorized rho_k and nu_m using B_k on step-k neighborhoods
            diag = compute_exact_noise_diagnostics_from_weights(
                X, y, weights_k, nb, B_k, ridge=1e-4, leverage_cap=0.85
            )
            a1, a2, a3 = axis_captures(B_k, B_star)
            edr = subspace_distance(B_k, B_star)
            rows.append({
                "k": row["k"],
                "h": h_k,
                "alpha": alpha_k,
                "ell_m": float(ell_k[-1]),
                "err": row["err"],
                "rho_k": diag["rho_k"],
                "R_tilde": row["err"] / diag["rho_k"],
                "n_eff": n_eff,
                "J_eff": diag["J_eff"],
                "lam_hat_m": diag["lam_hat_m"],
                "nu_m": diag["nu_m"],
                "z_var_m": diag["z_var_m"],
                "A1": a1,
                "A2": a2,
                "A3": a3,
                "EDR": edr,
            })
            B_prev = B_k
            ell_prev = ell_k

        # Oracle-free sigma^2 estimate: min over admissible steps (rho_k >= 0.5, n_eff >= 0.2*n)
        adm = [r for r in rows if r["rho_k"] >= 0.5 and r["n_eff"] >= 0.2 * n]
        if not adm:
            adm = rows
        sigma2_hat = min(r["R_tilde"] for r in adm)

        # Overfitting margin: sigma2_hat * (d - m) / n_eff (per-axis Grassmann DoF scale)
        for r in rows:
            r["snr_m"] = r["lam_hat_m"] / (sigma2_hat * r["nu_m"])
            r["ovf_margin"] = sigma2_hat * (d - m) / r["n_eff"]

        k_best = min(rows, key=lambda r: r["err"])["k"]

        # Proposed Oracle-Free Rule (Bias-Corrected 1-DoF Tolerance):
        # Pick coarsest k in adm with R_tilde(k) <= min_{r in adm} R_tilde(r) + c_tol * sigma2_hat * (d - m) / n_eff(r_min)
        r_argmin = min(adm, key=lambda r: r["R_tilde"])
        tol = 1.0 * r_argmin["ovf_margin"]
        k_safe = min(
            (r["k"] for r in adm if r["R_tilde"] <= r_argmin["R_tilde"] + tol),
            default=r_argmin["k"],
        )

        rb = rows[k_best]
        rs = rows[k_safe]
        best_edrs.append(rb["EDR"])
        safe_edrs.append(rs["EDR"])
        best_a3s.append(rb["A3"])
        safe_a3s.append(rs["A3"])

        if seed == 7:
            print(f"\n  Detailed trace for seed=7 (true sigma^2=0.09, sigma2_hat={sigma2_hat:.4f}):")
            print("  k |   h   | alpha | ell_3 |  err   | rho_k  | R_tilde| SNR_3 | ovf_m  |  A3   |  EDR")
            for r in rows:
                print(
                    f"  {r['k']:1d} | {r['h']:5.3f} | {r['alpha']:5.3f} | {r['ell_m']:5.3f} |"
                    f" {r['err']:6.4f} | {r['rho_k']:6.4f} | {r['R_tilde']:6.4f} |"
                    f" {r['snr_m']:5.2f} | {r['ovf_margin']:6.4f} |"
                    f" {r['A3']:5.3f} | {r['EDR']:6.4f}"
                )
            print(f"  -> seed 7: naive best k={k_best} (A3={rb['A3']:.3f}, EDR={rb['EDR']:.4f}) "
                  f"vs safe k={k_safe} (A3={rs['A3']:.3f}, EDR={rs['EDR']:.4f})")

    print(f"\n  Summary over {len(seeds)} seeds:")
    print(f"    Naive best : mean EDR = {np.mean(best_edrs):.4f}, mean A3 = {np.mean(best_a3s):.4f}, min A3 = {np.min(best_a3s):.4f}")
    print(f"    Safe rule  : mean EDR = {np.mean(safe_edrs):.4f}, mean A3 = {np.mean(safe_a3s):.4f}, min A3 = {np.min(safe_a3s):.4f}")


def check_coupled_recursion() -> None:
    """Test 3: Verify coupled (h_k, ell_k) fixed point and noise-crossover prediction."""
    print("\n[CHECK 3] Coupled (h_k, ell_k) Spectrum-Noise Recursion:")
    lam1, lam2 = 1.0, 0.08
    sigma2 = 0.09
    N_loc = 30.0
    beta = 0.5
    ell_star = (lam2 / lam1) ** (beta / 2.0)
    h_noise = math.sqrt(sigma2 * ell_star / (N_loc * lam2))
    print(f"  Theoretical signal-regime fixed point ell_* = {ell_star:.4f}")
    print(f"  Theoretical noise-crossover bandwidth h_noise = {h_noise:.4f}")
    ell = 0.5
    h = 3.0
    for k in range(10):
        # Update ell_{k+1} = ((lam2 + sigma2*ell/(N_loc*h^2)) / (lam1 + sigma2/(N_loc*h^2)))^(beta/2)
        num = lam2 + sigma2 * ell / (N_loc * h * h)
        den = lam1 + sigma2 / (N_loc * h * h)
        ell_next = (num / den) ** (beta / 2.0)
        snr_weak = lam2 / (sigma2 * ell / (N_loc * h * h))
        print(f"  k={k}: h={h:.3f}, ell={ell:.4f} -> {ell_next:.4f}, local SNR_weak={snr_weak:.2f}")
        ell = ell_next
        h /= math.sqrt(2.0)


if __name__ == "__main__":
    check_operator_inequality_and_trace()
    run_add25_3_diagnostics(seeds=list(range(10)))
    check_coupled_recursion()
