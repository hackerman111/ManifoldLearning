import numpy as np
from scipy import integrate, optimize

rng = np.random.default_rng(2026)

print("=== 1. Falsification of Theorem 2 Part 4 (Global Collapse Scale) ===")
# Check H_sig^2 vs (d-m) * Var(T_quad)
# Exact scaling from draft_p1.md:275:
# H_sig = n * lam_m * v_perp
# Var(T_lin) = sigma^2 * n * lam_m * v_perp
# Var(T_quad) = sigma^4 * n * v_perp / (N_loc * v_m)
# Setting H_sig^2 == (d-m) * Var(T_quad) gives:
#   n^2 * lam_m^2 * v_perp^2 == (d-m) * sigma^4 * n * v_perp / (N_loc * v_m)
#   => v_m_true = (d-m) * sigma^4 / (n * N_loc * lam_m^2 * v_perp)
# Prover's formula in Theorem 2 Part 4 (line 61 & 275):
#   v_m_prover = (sigma^2 / lam_m) * sqrt((d-m) / (n * N_loc))

n, d, m = 1000, 25, 3
N_loc = 60.0
sigma = 0.05
lam_m = 0.05
v_perp = 0.5

assouad_ratio = n * lam_m / (sigma**2 * (d - m))
v_m_loc = sigma**2 / (N_loc * lam_m)
v_m_true = (d - m) * sigma**4 / (n * N_loc * lam_m**2 * v_perp)
v_m_prover = (sigma**2 / lam_m) * np.sqrt((d - m) / (n * N_loc))

H_sig = n * lam_m * v_perp
def ratio_quad_to_H2(v_m):
    var_quad = sigma**4 * n * v_perp / (N_loc * v_m)
    return (d - m) * var_quad / (H_sig**2)

print(f"Assouad SNR n*lam_m / (sigma^2*(d-m)) = {assouad_ratio:.2f} >> 1")
print(f"v_m_loc    = {v_m_loc:.6e}")
print(f"v_m_true   = {v_m_true:.6e}  -> (d-m)Var(T_quad)/H_sig^2 = {ratio_quad_to_H2(v_m_true):.6f}")
print(f"v_m_prover = {v_m_prover:.6e}  -> (d-m)Var(T_quad)/H_sig^2 = {ratio_quad_to_H2(v_m_prover):.6e}")
print(f"Is v_m_prover < v_m_loc? {v_m_prover < v_m_loc} (ratio = {v_m_prover/v_m_loc:.4f})")
assert ratio_quad_to_H2(v_m_true) == 1.0 or np.isclose(ratio_quad_to_H2(v_m_true), 1.0)
assert v_m_prover > v_m_loc, "Counterexample: v_m_prover exceeds v_m_loc despite n*lam_m >> sigma^2*(d-m)!"

print("\n=== 2. Falsification of Lemma B Part 2 Uniform-Weight Equality Edge Case ===")
# Two disjoint centers with uniform weights a_ji = 1/k_j; center 1 has gamma_1 != 0, center 2 has gamma_2 = 0
k1, k2 = 12, 12
n_b = k1 + k2
d_b, m_b = 5, 2
X_b = rng.standard_normal((n_b, d_b))
B_star = np.eye(d_b, m_b)
u = np.zeros(d_b); u[m_b] = 1.0  # unit vector in S_star^\perp
a_idx = 1  # second axis
sigma_b = 0.5

def center_vecs(X_sub, N_j):
    k_j = X_sub.shape[0]
    a_j = np.ones(k_j) / k_j
    mu_j = a_j @ X_sub
    Xc = X_sub - mu_j
    Z = Xc @ B_star
    Sig = Z.T @ (a_j[:, None] * Z)
    H = np.outer(np.ones(k_j), a_j) + Z @ np.linalg.inv(Sig) @ Z.T @ np.diag(a_j)
    v_u = Xc @ u
    p_sub = (a_j[:, None] * Z @ np.linalg.inv(Sig))[:, a_idx]
    q_sub = (np.eye(k_j) - H).T @ (a_j * v_u)
    return p_sub, q_sub

p1_sub, q1_sub = center_vecs(X_b[:k1], float(k1))
p2_sub, q2_sub = center_vecs(X_b[k1:], float(k2))
p1 = np.concatenate([p1_sub, np.zeros(k2)])
q1 = np.concatenate([q1_sub, np.zeros(k2)])
p2 = np.concatenate([np.zeros(k1), p2_sub])
q2 = np.concatenate([np.zeros(k1), q2_sub])

gammas = [1.0, 0.0]
Ns = [float(k1), float(k2)]
Q = -Ns[0]*(np.outer(p1, q1) + np.outer(q1, p1)) - Ns[1]*(np.outer(p2, q2) + np.outer(q2, p2))
var_lin = 4 * sigma_b**2 * np.sum((Ns[0]*gammas[0]*q1 + Ns[1]*gammas[1]*q2)**2)
var_quad = 2 * sigma_b**4 * np.sum(Q**2)
exact_ratio = (var_lin + var_quad) / var_lin
snr1_sq = gammas[0]**2 / (sigma_b**2 * np.sum(p1**2))
rhs_active_only = 1.0 + 1.0 / snr1_sq
print(f"Exact Var(DF)/Var(T_lin) = {exact_ratio:.6f}")
print(f"RHS (summing only omega>0) = {rhs_active_only:.6f}")
print(f"Strict gap despite uniform weights: {exact_ratio - rhs_active_only:.6f} > 0")
assert exact_ratio > rhs_active_only + 1e-6

print("\n=== 3. Stress-Test Lemma A (Parts 1, 2, 3) ===")
# Parts 1 & 2: extreme anisotropy, near-singular Sigma_j, tau_j = 0 and tau_j > 0
for trial in range(50):
    m_a = rng.integers(1, 5)
    k_j = rng.integers(m_a + 1, 25)
    h_k = 10.0 ** rng.uniform(-2, 1)
    ell = np.sort(10.0 ** rng.uniform(-4, 0, size=m_a))[::-1]
    ell[0] = 1.0
    h_axes = h_k / np.sqrt(ell)
    # Generate points inside ellipsoid t_ji < 1
    U_pts = rng.standard_normal((k_j, m_a))
    norms = np.linalg.norm(U_pts, axis=1, keepdims=True)
    radii = rng.uniform(0.05, 0.99, size=(k_j, 1))
    U_pts = U_pts / norms * radii
    # Make some trials near-singular
    if trial % 5 == 0 and m_a >= 2:
        U_pts[:, -1] *= 1e-3
    t_ji = np.sum(U_pts**2, axis=1)
    w_ji = np.maximum(1.0 - t_ji**2, 0.0)
    N_j = np.sum(w_ji)
    a_ji = w_ji / N_j
    Z_raw = U_pts * h_axes[None, :]
    mu_z = a_ji @ Z_raw
    Z = Z_raw - mu_z
    Sig = Z.T @ (a_ji[:, None] * Z)
    if np.linalg.eigvalsh(Sig)[0] <= 1e-12:
        continue
    Sig_tilde = (Sig / h_axes[:, None]) / h_axes[None, :]
    lam_min_Sig = np.linalg.eigvalsh(Sig)[0]
    lam_min_tilde = np.linalg.eigvalsh(Sig_tilde)[0]
    sigma_i_sq = rng.uniform(0.1, 2.0, size=k_j)
    sig_min_sq, sig_max_sq = sigma_i_sq.min(), sigma_i_sq.max()
    for tau_j in [0.0, 1e-4, 0.5]:
        G = Sig + tau_j * np.eye(m_a)
        Ginv = np.linalg.inv(G)
        delta = rng.uniform(0.1, 0.9)
        S_mask = w_ji >= delta
        for a in range(m_a):
            v = Ginv[:, a]
            vz = Z @ v
            V_exact = np.sum((a_ji**2) * sigma_i_sq * (vz**2))
            V_upper = sig_max_sq / N_j * Ginv[a, a]
            theta = np.sum(a_ji[S_mask] * (vz[S_mask]**2)) / (v @ Sig @ v)
            factor = (lam_min_Sig / (lam_min_Sig + tau_j)) * (ell[a] / (h_k**2 + tau_j * ell[a]))
            lb1 = (delta * theta / N_j) * sig_min_sq * factor
            lb2 = (lam_min_tilde / (4.0 * k_j)) * sig_min_sq * factor
            assert lb1 <= V_exact + 1e-12, f"LB1 violated: {lb1} > {V_exact}"
            assert lb2 < V_exact + 1e-12, f"LB2 violated: {lb2} >= {V_exact}"
            assert V_exact <= V_upper + 1e-12, f"Upper violated: {V_exact} > {V_upper}"
            assert np.max(np.linalg.norm(Z / h_axes[None, :], axis=1)) < 2.0
print("Lemma A Parts 1-2: PASS across 50 adversarial trials.")

# Part 3: Epanechnikov alpha_k = 0 ratios
for m_e in [1, 2, 3]:
    h_axes = np.linspace(0.01, 2.0, m_e)
    if m_e == 1:
        num = integrate.quad(lambda u: (1 - u**4)**2 * u**2 * np.exp(-0.25*h_axes[0]**2*u**2), -1, 1)[0]
        den = integrate.quad(lambda u: (1 - u**4) * u**2 * np.exp(-0.25*h_axes[0]**2*u**2), -1, 1)[0]
        num0 = integrate.quad(lambda u: (1 - u**4)**2 * np.exp(-0.25*h_axes[0]**2*u**2), -1, 1)[0]
        den0 = integrate.quad(lambda u: (1 - u**4) * np.exp(-0.25*h_axes[0]**2*u**2), -1, 1)[0]
        assert num/den >= 8.0/(m_e + 10) - 1e-12
        assert num0/den0 >= 8.0/(m_e + 8) - 1e-12
    else:
        # Monte Carlo on unit ball
        pts = rng.standard_normal((200000, m_e))
        pts /= np.linalg.norm(pts, axis=1, keepdims=True)
        r = rng.uniform(0, 1, size=200000)**(1.0/m_e)
        U = pts * r[:, None]
        r2 = np.sum(U**2, axis=1)
        K = 1.0 - r2**2
        wt = np.exp(-0.25 * np.sum((U * h_axes[None, :])**2, axis=1))
        ratio_a = np.mean((K**2) * (U[:, -1]**2) * wt) / np.mean(K * (U[:, -1]**2) * wt)
        ratio_0 = np.mean((K**2) * wt) / np.mean(K * wt)
        assert ratio_a >= 8.0/(m_e + 10) - 1e-3, f"m={m_e}: {ratio_a} < {8/(m_e+10)}"
        assert ratio_0 >= 8.0/(m_e + 8) - 1e-3, f"m={m_e}: {ratio_0} < {8/(m_e+8)}"
print("Lemma A Part 3: PASS.")

print("\n=== 4. Stress-Test Lemma C & Add(25,3) Numbers ===")
lam1 = 1.0
lam3 = integrate.quad(lambda z: (0.35 / np.cosh(z)**2)**2 * np.exp(-0.5*z**2)/np.sqrt(2*np.pi), -10, 10)[0]
sigma_add = 0.3
N_loc_add = 30.0
beta_add = 0.5
k0 = sigma_add**2 / N_loc_add
rho3 = lam3 / k0
ell_star3 = (lam3 / lam1)**(beta_add / 2)
Psi = lambda l: (2*lam3 / (lam1 + k0 + (lam3 - k0)/l))**(beta_add / 2)
ell_crit = optimize.brentq(lambda l: l - Psi(l), ell_star3, 1.0)
h_crit_oracle = np.sqrt(ell_star3 / (rho3 - 1))
h_crit_eq = np.sqrt(ell_crit / (rho3 - 1))
kappa_3 = (3 + 4) / ((3 + 2)*(3 + 6))
h_crit_epan = np.sqrt(sigma_add**2 * ell_star3 / (kappa_3 * N_loc_add * lam3))
print(f"Add(25,3): lam3={lam3:.5f}, rho3={rho3:.2f}, ell_star3={ell_star3:.4f}, ell_crit={ell_crit:.4f}")
print(f"h_crit_oracle={h_crit_oracle:.4f}, h_crit_eq={h_crit_eq:.4f}, h_crit_epan={h_crit_epan:.4f}")
assert np.isclose(lam3, 0.05689, atol=1e-4)
assert np.isclose(ell_crit, 0.5674, atol=1e-3)
assert np.isclose(h_crit_eq, 0.1777, atol=1e-3)
print("Lemma C & Add(25,3) numbers: PASS.")

print("\n=== 5. Stress-Test Lemma D ===")
# Test symmetric non-Gaussian Z (Laplace) and non-quadratic g1 with g1'' >= gamma_min
Z_lap = rng.laplace(loc=1.3, scale=0.7, size=500000)
mu_lap = 1.3
W_lap = Z_lap - mu_lap
gamma_min = 0.8
# g1(z) = 0.4*z^2 + 0.1*z^4 + 0.2*z^3 + 0.5*cos(z) -> g1''(z) = 0.8 + 1.2*z^2 + 1.2*z - 0.5*cos(z)
# Make sure g1'' >= gamma_min: 0.4*z^2 + 0.25*z^4 + 0.3*z^3 -> g1'' = 0.8 + 3*z^2 + 1.8*z = 0.8 + 3(z+0.3)^2 - 0.27 >= 0.53
# Use g1(z) = 0.4*z^2 + 0.1*z^4 + 0.3*sinh(0.5*z) -> g1''(z) = 0.8 + 1.2*z^2 + 0.075*sinh(0.5*z) (wait sinh can be negative)
# Use g1(z) = 0.4*z^2 + 0.05*z^4 + 0.2*z^3 + 0.3*z^2 => g1''(z) = 1.4 + 0.6*z^2 + 1.2*z = 0.8 + 0.6*(z+1)^2 >= 0.8!
g1 = lambda z: 0.7*z**2 + 0.05*z**4 + 0.2*z**3
y_lap = g1(Z_lap)
X_design = np.column_stack([np.ones_like(W_lap), W_lap])
coef, *_ = np.linalg.lstsq(X_design, y_lap, rcond=None)
bias_sq = np.mean((y_lap - X_design @ coef)**2)
lb_d = (gamma_min**2 / 4.0) * np.var(W_lap**2)
print(f"Lemma D (Laplace): bias_sq={bias_sq:.6f} >= lb={lb_d:.6f}")
assert bias_sq >= lb_d - 1e-3
print("Lemma D: PASS.")
