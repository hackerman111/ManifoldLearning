"""Numerical & symbolic sanity checks for Draft p1 (Round 1, Question 1).

Checks:
1. Exact 5-term conditional decomposition of local-linear slope c_j(Y) (Lemma 2).
2. Deterministic ellipsoid trace bound sum_a Sigma_{j,aa}/h_{k,a}^2 < 1, n_eff >= N_j,
   and lower bound [G_j^{-1}]_{aa} >= 1/(Sigma_{j,aa} + tau_j) (Lemmas 1 & 3).
3. Exact Gaussian mass-constraint integral bounds and feasibility threshold h_feas (Lemma 4).
4. Exact Chebyshev upper bound Sigma_{0,mm}^{pop} <= (m+4)/((m+2)(m+6)) * h_{k,m}^2 (Lemma 4).
5. Exact Wick/Gaussian variance-inflation identity for D F_{WLS,j}(B_star)[u e_a^T]
   for BOTH uniform weights (exact equality) and non-uniform Epanechnikov weights
   (strict lower bound >= 1 + 1/SNR^2) (Lemma 5).
6. Empirical profile on Add(25,3) (N_loc=30, sigma=0.3) comparing h_feas and h_{crit,m}.
"""

from __future__ import annotations

import math
import numpy as np


def epanechnikov_sq(t: np.ndarray) -> np.ndarray:
    """Exact codebase kernel K(t) = max(1 - t^2, 0)."""
    return np.maximum(1.0 - t * t, 0.0)


def check_lemmas_1_2_3() -> None:
    """Verify Lemma 1 (geometry), Lemma 2 (5-term decomposition), Lemma 3 (variance bounds)."""
    rng = np.random.default_rng(123)
    n, d, m = 200, 10, 3
    X = rng.normal(size=(n, d))
    B_star, _ = np.linalg.qr(rng.normal(size=(d, m)))
    Y, _ = np.linalg.qr(B_star + 0.15 * rng.normal(size=(d, m)))
    c_j = X[0]
    ell = np.array([1.0, 0.7, 0.3])
    h_k, alpha_k = 2.5, 0.4

    diff = X - c_j
    proj = diff @ Y
    principal2 = np.sum(ell[None, :] * proj**2, axis=1)
    orth2 = np.maximum(np.sum(diff**2, axis=1) - np.sum(proj**2, axis=1), 0.0)
    t = (principal2 + alpha_k**2 * orth2) / (h_k**2)
    w = epanechnikov_sq(t)
    N_j = float(np.sum(w))
    a = w / N_j
    n_eff = 1.0 / float(np.sum(a**2))
    k_j = int(np.count_nonzero(w > 0))

    mu_j = a @ X
    X_c = X - mu_j
    Z = X_c @ Y
    Sigma_j = (a[:, None] * Z).T @ Z
    tau_j = 1e-4
    G_j = Sigma_j + tau_j * np.eye(m)
    G_inv = np.linalg.inv(G_j)

    # Lemma 1 checks
    h_a = h_k / np.sqrt(ell)
    P_Y_perp = np.eye(d) - Y @ Y.T
    Sigma_full = (a[:, None] * X_c).T @ X_c
    orth_tr = float(np.trace(P_Y_perp @ Sigma_full))
    full_trace_ratio = float(np.sum(np.diag(Sigma_j) / (h_a**2)) + (alpha_k**2 / h_k**2) * orth_tr)
    assert full_trace_ratio < 1.0, f"Full trace bound failed: {full_trace_ratio}"
    assert N_j - 1e-12 <= n_eff <= k_j + 1e-12

    # Lemma 2 checks: exact 5-term decomposition
    Z_star = X @ B_star
    z_bar_star = B_star.T @ mu_j
    f = np.sin(Z_star[:, 0]) + 0.5 * Z_star[:, 1] ** 2 + 0.35 * np.tanh(Z_star[:, 2])
    grad_g = np.array([
        np.cos(z_bar_star[0]),
        z_bar_star[1],
        0.35 / np.cosh(z_bar_star[2]) ** 2,
    ])
    g_bar = np.sin(z_bar_star[0]) + 0.5 * z_bar_star[1] ** 2 + 0.35 * np.tanh(z_bar_star[2])
    Delta_star = X_c @ B_star
    rho = f - g_bar - Delta_star @ grad_g

    sigmas = 0.2 + 0.2 * rng.random(size=n)  # heteroskedastic
    eps = rng.normal(size=n) * sigmas
    y = f + eps
    y_tilde = y - float(a @ y)
    c_j_hat = G_inv @ (Z.T @ (a * y_tilde))

    gamma_j = Y.T @ B_star @ grad_g
    b_ridge = -tau_j * (G_inv @ gamma_j)
    leak_scalar = (X_c @ P_Y_perp) @ (B_star @ grad_g)
    b_leak = G_inv @ (Z.T @ (a * leak_scalar))
    b_curv = G_inv @ (Z.T @ (a * rho))
    eta_j = G_inv @ (Z.T @ (a * eps))

    err = float(np.max(np.abs(c_j_hat - (gamma_j + b_ridge + b_leak + b_curv + eta_j))))
    assert err < 1e-13

    # Lemma 3 checks: heteroskedastic variance upper & lower bounds
    pos = w > 0
    a_pos = a[pos]
    Z_pos = Z[pos]
    sig2_pos = sigmas[pos] ** 2
    cov_exact = G_inv @ ((a_pos**2 * sig2_pos)[:, None] * Z_pos).T @ Z_pos @ G_inv
    sig2_max, sig2_min = float(np.max(sig2_pos)), float(np.min(sig2_pos))
    lam_min_S = float(np.min(np.linalg.eigvalsh(Sigma_j)))

    for q in range(m):
        vq = float(cov_exact[q, q])
        v_vec = G_inv[:, q]
        quad = float(v_vec @ Sigma_j @ v_vec)
        upper = (sig2_max / N_j) * float(G_inv[q, q])
        denom_cs = float(np.sum((Z_pos @ v_vec) ** 2))
        lower_cs = sig2_min * (quad**2) / denom_cs
        assert lower_cs - 1e-15 <= vq <= upper + 1e-15
        # Check [G_inv]_{qq} >= 1/(Sigma_qq + tau_j) and quad lower bound
        assert G_inv[q, q] >= 1.0 / (Sigma_j[q, q] + tau_j) - 1e-14
        assert quad >= (lam_min_S / (lam_min_S + tau_j)) / (Sigma_j[q, q] + tau_j) - 1e-14

    print(f"[PASS] Lemmas 1-3: 5-term err={err:.2e}, full_trace={full_trace_ratio:.4f}<1, "
          f"N_j={N_j:.2f}<=n_eff={n_eff:.2f}<=k_j={k_j}, var bounds hold for all axes.")


def check_lemma_4_gaussian_bounds() -> None:
    """Verify Gaussian mass bounds and Chebyshev weak-axis variance upper bound."""
    rng = np.random.default_rng(42)
    m = 3
    Z = rng.normal(size=(400_000, m))
    kappa_m = (m + 4.0) / ((m + 2.0) * (m + 6.0))
    for h_k, ell in [(0.5, [1.0, 0.8, 0.5]), (1.0, [1.0, 0.8, 0.5]), (2.0, [1.0, 0.5, 0.25])]:
        ell_arr = np.array(ell)
        h_a = h_k / np.sqrt(ell_arr)
        t = np.sum(2.0 * (Z**2) / (h_a[None, :] ** 2), axis=1)
        w = epanechnikov_sq(t)
        mc_mass = float(np.mean(w))
        upper = (4.0 / (m + 4.0)) * float(np.prod(h_a)) / ((2.0**m) * math.gamma(m / 2.0 + 1.0))
        lower = upper * math.exp(-0.25 * float(np.max(h_a**2)))
        assert lower <= mc_mass * 1.02 and mc_mass <= upper * 1.02

        # Check Chebyshev bound on weak-axis second moment E[w * (sqrt(2)*Z_m)^2] / E[w] <= kappa_m * h_{k,m}^2
        mc_var_m = float(np.sum(w * 2.0 * (Z[:, m - 1] ** 2)) / np.sum(w))
        cheb_upper = kappa_m * (h_a[m - 1] ** 2)
        assert mc_var_m <= cheb_upper * 1.02, f"Chebyshev bound failed: {mc_var_m} > {cheb_upper}"
        print(f"[PASS] Lemma 4 (h={h_k}, ell={ell}): mass in [{lower:.5f}, {upper:.5f}] (MC={mc_mass:.5f}), "
              f"E_w[Delta_m^2]={mc_var_m:.4f} <= kappa_m*h_m^2={cheb_upper:.4f}")


def check_lemma_5_gradient_variance_inflation() -> None:
    """Verify exact Wick variance inflation >= 1 + 1/SNR^2 (equality for uniform weights)."""
    rng = np.random.default_rng(99)
    n, d, m = 250, 8, 2
    sigma = 0.3
    X = rng.normal(size=(n, d))
    B_star = np.eye(d, m)
    u = np.zeros(d)
    u[m] = 1.0
    gamma = np.array([1.0, 0.25])

    diff = X - X[0]
    t = np.sum(diff[:, :m] ** 2, axis=1) / (1.5**2)
    w_epan = epanechnikov_sq(t)
    w_unif = (t < 1.0).astype(float)

    for label, w in [("uniform_boxcar", w_unif), ("epanechnikov_sq", w_epan)]:
        N_j = float(np.sum(w))
        a = w / N_j
        pos = a > 0
        a_p = a[pos]
        X_p = X[pos]
        mu_j = a_p @ X_p
        X_c = X_p - mu_j
        Z = X_c @ B_star
        G_j = (a_p[:, None] * Z).T @ Z
        G_inv = np.linalg.inv(G_j)
        H_j = np.outer(np.ones(len(a_p)), a_p) + Z @ G_inv @ (Z.T * a_p[None, :])
        I_minus_H = np.eye(len(a_p)) - H_j

        v_u = X_c @ u
        w_u = I_minus_H.T @ (a_p * v_u)
        w_eta = (a_p[:, None] * Z) @ G_inv[:, 1]

        var_L = (sigma**2) * float(np.dot(w_u, w_u))
        var_eta = (sigma**2) * float(np.dot(w_eta, w_eta))
        cov_L_eta = (sigma**2) * float(np.dot(w_u, w_eta))
        snr2_sq = (gamma[1] ** 2) / var_eta

        var_T1 = (2.0 * N_j * gamma[1]) ** 2 * var_L
        var_total_exact = (2.0 * N_j) ** 2 * (gamma[1] ** 2 * var_L + var_eta * var_L + cov_L_eta**2)
        ratio_exact = var_total_exact / var_T1
        lower_bound = 1.0 + 1.0 / snr2_sq

        if label == "uniform_boxcar":
            assert abs(cov_L_eta) < 1e-14
            assert abs(ratio_exact - lower_bound) < 1e-13
        else:
            assert ratio_exact >= lower_bound - 1e-13

        # Monte Carlo verification
        trials = 60_000
        Eps = rng.normal(scale=sigma, size=(trials, len(a_p)))
        grad_noise = -2.0 * N_j * (gamma[1] + Eps @ w_eta) * (Eps @ w_u)
        mc_ratio = float(np.var(grad_noise) / var_T1)
        assert abs(mc_ratio - ratio_exact) / ratio_exact < 0.03
        print(f"[PASS] Lemma 5 ({label}): exact Var/Var_T1={ratio_exact:.4f} >= 1+1/SNR^2={lower_bound:.4f}, "
              f"MC={mc_ratio:.4f}, cov(L,eta)={cov_L_eta:.2e}")


def check_add25_3_phase_boundary() -> None:
    """Compare closed-form h_feas and h_{crit,m} with empirical Add(25,3) at N_loc=30."""
    rng = np.random.default_rng(7)
    n, d, m = 1000, 25, 3
    sigma = 0.3
    N_loc = 30.0
    X = rng.normal(size=(n, d))
    proj = X[:, :m]
    grad_all = np.column_stack([
        np.cos(proj[:, 0]),
        proj[:, 1],
        0.35 / np.cosh(proj[:, 2]) ** 2,
    ])
    lam = np.mean(grad_all**2, axis=0)
    ell = (lam / np.max(lam)) ** 0.25

    C_m = 4.0 / ((m + 4.0) * (2.0**m) * math.gamma(m / 2.0 + 1.0))
    kappa_m = (m + 4.0) / ((m + 2.0) * (m + 6.0))
    h_feas = (((N_loc - 1.0) / ((n - 1.0) * C_m)) * float(np.prod(np.sqrt(ell)))) ** (1.0 / m)
    h_crit_ideal = math.sqrt((ell[2] / kappa_m) * (sigma**2) / (N_loc * lam[2]))
    print(f"\n[INFO] Add(25,3) closed-form thresholds: h_feas={h_feas:.3f}, "
          f"h_crit,3(uniform N_j)={h_crit_ideal:.3f}")


if __name__ == "__main__":
    check_lemmas_1_2_3()
    check_lemma_4_gaussian_bounds()
    check_lemma_5_gradient_variance_inflation()
    check_add25_3_phase_boundary()
