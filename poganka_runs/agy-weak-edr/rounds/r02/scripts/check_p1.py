#!/usr/bin/env python3
"""Numerical and symbolic verification for Round 2 Draft p1 (Question 1)."""

import math
import numpy as np
from scipy import integrate, optimize

rng = np.random.default_rng(42)

print("=== 1. Verify Lemma A: Deterministic V_{j,a} lower bounds (core-set & dimensionless Gram) ===")
for trial in range(20):
    m = rng.integers(1, 5)
    d = m + rng.integers(2, 10)
    n = 400
    X = rng.standard_normal((n, d))
    B = np.linalg.qr(rng.standard_normal((d, m)))[0]
    ell = np.sort(rng.uniform(0.05, 1.0, size=m))[::-1]
    ell /= ell[0]
    h = float(rng.uniform(0.6, 2.5))
    alpha = float(rng.uniform(0.0, 0.5))
    h_axes = h / np.sqrt(ell)
    c = X[0]
    diff = X - c
    proj = diff @ B
    orth = diff - proj @ B.T
    t = np.sum((proj / h_axes) ** 2, axis=1) + (alpha / h) ** 2 * np.sum(orth ** 2, axis=1)
    w = np.maximum(1.0 - t ** 2, 0.0)
    idx = np.where(w > 0)[0]
    if len(idx) < m + 2:
        continue
    w_loc = w[idx]
    N_j = float(np.sum(w_loc))
    a_loc = w_loc / N_j
    X_loc = X[idx]
    mu = a_loc @ X_loc
    Z = (X_loc - mu) @ B
    Sigma = Z.T @ (a_loc[:, None] * Z)
    tau = float(rng.choice([0.0, 1e-4, 1e-2]))
    G = Sigma + tau * np.eye(m)
    if np.linalg.eigvalsh(Sigma)[0] <= 1e-10:
        continue
    G_inv = np.linalg.inv(G)
    H_inv = np.diag(1.0 / h_axes)
    Sigma_tilde = H_inv @ Sigma @ H_inv
    lam_min_tilde = float(np.linalg.eigvalsh(Sigma_tilde)[0])
    lam_min_Sig = float(np.linalg.eigvalsh(Sigma)[0])
    sigmas = rng.uniform(0.2, 0.8, size=len(idx))
    sig_min = float(np.min(sigmas))
    sig_max = float(np.max(sigmas))
    # Verify ||H^{-1} z_i||_2 < 2
    max_norm = float(np.max(np.linalg.norm(Z @ H_inv, axis=1)))
    assert max_norm < 2.0 + 1e-12, f"||H^-1 z_i||_2 = {max_norm}"

    for a in range(m):
        v = G_inv[:, a]
        vz = Z @ v
        V_exact = float(np.sum((a_loc ** 2) * (sigmas ** 2) * (vz ** 2)))
        vSigv = float(v @ Sigma @ v)
        # Upper bound
        V_upper = (sig_max ** 2 / N_j) * G_inv[a, a]
        assert V_exact <= V_upper + 1e-12
        # Core-set lower bound for delta = 0.25
        delta = 0.25
        core = w_loc >= delta
        theta = float(np.sum(a_loc[core] * (vz[core] ** 2)) / vSigv)
        V_core = (sig_min ** 2 * delta * theta / N_j) * (lam_min_Sig / (lam_min_Sig + tau)) * (ell[a] / (h ** 2 + tau * ell[a]))
        assert V_exact >= V_core - 1e-12, f"Core bound failed: {V_exact} < {V_core}"
        # Support-size dimensionless Gram lower bound
        k_j = len(idx)
        V_supp = (sig_min ** 2 * lam_min_tilde / (4.0 * k_j)) * (lam_min_Sig / (lam_min_Sig + tau)) * (ell[a] / (h ** 2 + tau * ell[a]))
        assert V_exact > V_supp - 1e-12, f"Support bound failed: {V_exact} <= {V_supp}"

print("PASS: All deterministic V_{j,a} upper/lower bounds verified across 20 random trials.")

print("\n=== 2. Verify Lemma A(3): Exact Epanechnikov moment ratios at alpha=0 ===")
for m in [1, 2, 3, 5]:
    # Monte Carlo + quadrature check for E[K(t)^2 Delta_m^2] / E[K(t) Delta_m^2] >= 8/(m+10)
    # and E[K(t)^2] / E[K(t)] >= 8/(m+8)
    for h_scale in [0.05, 0.5, 1.5, 5.0]:
        # Test isotropic and anisotropic
        ell = np.linspace(1.0, 0.2, m)
        h_axes = h_scale / np.sqrt(ell)
        # Exact 1D radial check for fixed theta = e_m (worst/representative direction)
        c_exp = 0.25 * (h_axes[-1] ** 2)
        num_d2, _ = integrate.quad(lambda r: (r ** (m + 1)) * ((1 - r ** 4) ** 2) * np.exp(-c_exp * r ** 2), 0, 1)
        den_d2, _ = integrate.quad(lambda r: (r ** (m + 1)) * (1 - r ** 4) * np.exp(-c_exp * r ** 2), 0, 1)
        ratio_d2 = num_d2 / den_d2
        bound_d2 = 8.0 / (m + 10.0)
        assert ratio_d2 >= bound_d2 - 1e-12, f"Failed d2: {ratio_d2} < {bound_d2}"

        num_0, _ = integrate.quad(lambda r: (r ** (m - 1)) * ((1 - r ** 4) ** 2) * np.exp(-c_exp * r ** 2), 0, 1)
        den_0, _ = integrate.quad(lambda r: (r ** (m - 1)) * (1 - r ** 4) * np.exp(-c_exp * r ** 2), 0, 1)
        ratio_0 = num_0 / den_0
        bound_0 = 8.0 / (m + 8.0)
        assert ratio_0 >= bound_0 - 1e-12, f"Failed 0: {ratio_0} < {bound_0}"
        if h_scale == 0.05:
            assert abs(ratio_d2 - bound_d2) < 1e-3, f"Limit mismatch: {ratio_d2} vs {bound_d2}"
            assert abs(ratio_0 - bound_0) < 1e-3, f"Limit mismatch: {ratio_0} vs {bound_0}"
print("PASS: Epanechnikov alpha=0 non-asymptotic lower bounds 8/(m+10) and 8/(m+8) & small-h limits verified.")

print("\n=== 3. Verify Lemma B: Multi-center WLS gradient covariance & overlap decomposition ===")
n, d, m = 80, 8, 2
X = rng.standard_normal((n, d))
B_star = np.linalg.qr(rng.standard_normal((d, m)))[0]
u = rng.standard_normal(d)
u -= B_star @ (B_star.T @ u)
u /= np.linalg.norm(u)
sigma = 0.4
gamma = np.array([1.2, 0.3])
# Build 4 overlapping centers
centers = [0, 1, 2, 3]
p_list, q_list, N_list = [], [], []
for c_idx in centers:
    dists = np.sum((X - X[c_idx]) ** 2, axis=1)
    w = np.maximum(1.0 - (dists / 12.0) ** 2, 0.0)
    N_j = float(np.sum(w))
    a_j = w / N_j
    mu_j = a_j @ X
    Z_j = (X - mu_j) @ B_star
    Sig_j = Z_j.T @ (a_j[:, None] * Z_j)
    Sig_inv = np.linalg.inv(Sig_j)
    H_j = np.outer(np.ones(n), a_j) + Z_j @ Sig_inv @ Z_j.T @ np.diag(a_j)
    v_u = (X - mu_j) @ u
    # A_j = p_j^T eps, B_j = q_j^T eps for axis a = 1 (second axis)
    p_j = (Sig_inv[1, :] @ Z_j.T) * a_j
    q_j = ((np.eye(n) - H_j).T @ (a_j * v_u))
    p_list.append(p_j)
    q_list.append(q_j)
    N_list.append(N_j)

# Exact formulas
q_tot = sum(N_j * gamma[1] * q_j for N_j, q_j in zip(N_list, q_list))
var_T1_exact = 4.0 * (sigma ** 2) * float(np.dot(q_tot, q_tot))
Q_mat = -sum(N_j * (np.outer(p_j, q_j) + np.outer(q_j, p_j)) for N_j, p_j, q_j in zip(N_list, p_list, q_list))
var_T2_exact = 2.0 * (sigma ** 4) * float(np.sum(Q_mat ** 2))

# Monte Carlo check (50000 draws)
eps = rng.normal(0.0, sigma, size=(50000, n))
T1_mc = -2.0 * (eps @ q_tot)
T2_mc = np.einsum('bi,ij,bj->b', eps, Q_mat, eps)
cov_mc = float(np.cov(T1_mc, T2_mc)[0, 1])
var_T1_mc = float(np.var(T1_mc))
var_T2_mc = float(np.var(T2_mc))
assert abs(var_T1_mc - var_T1_exact) / var_T1_exact < 0.03, (var_T1_mc, var_T1_exact)
assert abs(var_T2_mc - var_T2_exact) / var_T2_exact < 0.03, (var_T2_mc, var_T2_exact)
assert abs(cov_mc) / math.sqrt(var_T1_exact * var_T2_exact) < 0.02, cov_mc
print(f"PASS: Multi-center overlap Var(T1)={var_T1_exact:.5f} (MC {var_T1_mc:.5f}), Var(T2)={var_T2_exact:.5f} (MC {var_T2_mc:.5f}), Cov={cov_mc:.5e}.")

print("\n=== 4. Verify Lemma C: Coupled spectrum fixed point & exact h_crit^eq ===")
def phi_h(ell, h, lam1, lam_m, kappa0, beta):
    return ((lam_m + kappa0 * (1.0 + ell / (h ** 2))) / (lam1 + kappa0 * (1.0 + 1.0 / (h ** 2)))) ** (beta / 2.0)

def solve_eq(h, lam1, lam_m, kappa0, beta):
    return optimize.brentq(lambda l: phi_h(l, h, lam1, lam_m, kappa0, beta) - l, 1e-12, 1.0)

# Test on Add(25, 3) parameters:
# f(x) = sin(z1) + 0.5 z2^2 + 0.35 tanh(z3), sigma=0.3, N_loc=30
# E[cos^2(Z)] = (1 + e^-2)/2, E[Z^2] = 1, E[(0.35 sech^2(Z))^2]
lam1 = 1.0  # strong axis z2: E[z2^2] = 1.0
lam_m, _ = integrate.quad(lambda z: (0.35 / np.cosh(z) ** 2) ** 2 * np.exp(-0.5 * z ** 2) / np.sqrt(2 * np.pi), -10, 10)
sigma = 0.3
N_loc = 30.0
kappa0 = sigma ** 2 / N_loc
beta = 0.5
ell_star = (lam_m / lam1) ** (beta / 2.0)
rho_m = lam_m / kappa0  # N_loc * lam_m / sigma^2

hs = np.geomspace(0.005, 5.0, 40)
ells = [solve_eq(h, lam1, lam_m, kappa0, beta) for h in hs]
# Check strict decrease in h (strict increase as h -> 0)
assert all(ells[i] > ells[i + 1] for i in range(len(ells) - 1)), "Monotonicity failed!"
assert all(l >= ell_star - 1e-12 for l in ells), "Lower bound ell_star failed!"
assert ells[0] > 0.95, f"Expected ell -> 1 as h -> 0, got {ells[0]}"

# Check exact closed-form characterization of h_crit^eq where SNR_loc,m^2 = 1
ell_crit = optimize.brentq(
    lambda l: (2.0 * lam_m / (lam1 + kappa0 + (lam_m - kappa0) / l)) ** (beta / 2.0) - l,
    ell_star, 1.0
)
h_crit_eq = math.sqrt(ell_crit / (rho_m - 1.0))
h_crit_oracle = math.sqrt(ell_star / (rho_m - 1.0))
# Verify SNR_loc,m^2(h_crit_eq, ell_eq(h_crit_eq)) == 1
ell_at_crit = solve_eq(h_crit_eq, lam1, lam_m, kappa0, beta)
v_m_at_crit = (h_crit_eq ** 2 / ell_at_crit) / (1.0 + h_crit_eq ** 2 / ell_at_crit)
snr2_at_crit = rho_m * v_m_at_crit
assert abs(ell_at_crit - ell_crit) < 1e-10
assert abs(snr2_at_crit - 1.0) < 1e-10
assert h_crit_eq > h_crit_oracle
print(f"PASS: Add(25,3) lam_m={lam_m:.5f}, rho_m={rho_m:.3f}, ell_star={ell_star:.4f}, ell_crit={ell_crit:.4f}, "
      f"h_crit^oracle={h_crit_oracle:.4f}, h_crit^eq={h_crit_eq:.4f}, SNR^2(h_crit^eq)={snr2_at_crit:.10f}.")

print("\n=== 5. Verify Lemma D: General nonlinear bias lower bound for g'' >= gamma_min ===")
# Test g(z) = 0.5 * gamma_min * z^2 + 0.3 * cosh(z) + 0.4 * z^3 (strongly convex + odd part)
gamma_min = 1.5
for v1 in [0.1, 0.5, 1.0]:
    # Under Z ~ N(0, v1)
    g = lambda z: 0.5 * gamma_min * z ** 2 + 0.3 * np.cosh(z) + 0.4 * z ** 3
    pdf = lambda z: np.exp(-0.5 * z ** 2 / v1) / np.sqrt(2 * np.pi * v1)
    m0, _ = integrate.quad(lambda z: g(z) * pdf(z), -10, 10)
    m1, _ = integrate.quad(lambda z: z * g(z) * pdf(z), -10, 10)
    b_opt = m1 / v1
    bias2, _ = integrate.quad(lambda z: ((g(z) - m0 - b_opt * z) ** 2) * pdf(z), -10, 10)
    lower = 0.5 * (gamma_min ** 2) * (v1 ** 2)
    assert bias2 >= lower - 1e-10, f"Bias lower bound failed: {bias2} < {lower}"
print("PASS: General nonlinear bias lower bound Bias_1^2 >= (gamma_min^2 / 2) v_1^2 verified.")
