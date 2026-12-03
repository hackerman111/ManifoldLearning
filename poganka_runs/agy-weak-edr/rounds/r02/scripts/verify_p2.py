"""Adversarial verification and falsification script for Round 2 draft p2."""
import numpy as np
from scipy import integrate

rng = np.random.default_rng(2026)

print("=== 1. Lemma A: Exact conditional expectations & bounds ===")
for u_b in [1e-4, 1e-2, 0.1, 0.25, 0.5, 1.0, 5.0, 20.0]:
    # w = u_b + sqrt(u_b) * Z, Z ~ N(0, 1)
    def pdf(z):
        return np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
    e_wtanh, _ = integrate.quad(lambda z: (u_b + np.sqrt(u_b)*z) * np.tanh(u_b + np.sqrt(u_b)*z) * pdf(z), -12, 12)
    e_diff2, _ = integrate.quad(lambda z: ((u_b + np.sqrt(u_b)*z) * np.tanh(u_b + np.sqrt(u_b)*z) - u_b)**2 * pdf(z), -12, 12)
    e_tanh2, _ = integrate.quad(lambda z: np.tanh(u_b + np.sqrt(u_b)*z)**2 * pdf(z), -12, 12)
    assert abs(e_wtanh - u_b) < 1e-9, f"E[w tanh w] != u_b at u_b={u_b}"
    assert e_diff2 / u_b <= min(1.0, 4.0 * u_b) + 1e-12, f"Bound 1 failed at u_b={u_b}"
    assert e_tanh2 <= min(1.0, 2.0 * u_b) + 1e-12, f"Bound 2 failed at u_b={u_b}"
print("Lemma A conditional bounds: PASS")

print("\n=== 2. Theorem 1: Orthographic chart inequality ===")
min_ratio = np.inf
for q in [1, 3, 10]:
    for _ in range(5000):
        th = rng.normal(size=q)
        th = th / np.linalg.norm(th) * rng.uniform(0, 0.5)
        b = np.concatenate([[np.sqrt(1 - np.dot(th, th))], th])
        bhat = rng.normal(size=q + 1)
        bhat /= np.linalg.norm(bhat)
        btilde = bhat if bhat[0] >= 0 else -bhat
        th_hat = btilde[1:]
        lhs = 1.0 - np.dot(btilde, b)**2
        rhs = np.sum((th_hat - th)**2) / 3.0
        assert lhs + 1e-12 >= rhs, f"Chart inequality failed: {lhs} < {rhs}"
        if rhs > 1e-12:
            min_ratio = min(min_ratio, lhs / (3.0 * rhs))
print(f"Theorem 1 chart inequality: PASS (min ratio lhs / ||th_hat - th||^2 = {min_ratio:.6f} >= 1/3)")

print("\n=== 3. Algorithm 1 Step 2 vs Theorem 2 Part 3 Counterexample ===")
# Theorem 2 Part 3 claims: if SNR_eff^2 - Delta_a > (5/4 + beta_k)*(kappa_snr + 1) - 1,
# then SNR_hat^2 > kappa_snr, "so axis a is not frozen."
# Counterexample: Algorithm 1 Step 2 ALSO freezes axis a if SNR_hat^2 / a_shr^2 < kappa_snr!
kappa_snr = 4.0
a_shr = np.sqrt(2.0)  # standard shrink factor > 1 (e.g., sqrt(2) or 2)
beta_k = 0.0
Delta_a = 0.1
# Choose SNR_eff^2 just above (5/4 + 0)*(4 + 1) - 1 + 0.1 = 5.35, say 6.0
# With sigma_hat^2 = sigma^2 (zero noise realization), SNR_hat^2 = SNR_eff^2 = 6.0.
snr_eff2 = 6.0
thm2_p3_rhs = (1.25 + beta_k) * (kappa_snr + 1.0) - 1.0
snr_hat2 = snr_eff2  # exact noiseless realization
assert snr_eff2 - Delta_a > thm2_p3_rhs, "Hypothesis of Thm 2 Part 3 holds"
assert snr_hat2 > kappa_snr, "SNR_hat^2 > kappa_snr holds"
triggers_branch2_freeze = (snr_hat2 / (a_shr**2) < kappa_snr)
print(f"Thm 2 Part 3 hyp holds ({snr_eff2 - Delta_a:.2f} > {thm2_p3_rhs:.2f}), "
      f"SNR_hat^2={snr_hat2:.2f} > kappa_snr={kappa_snr:.2f}, "
      f"YET SNR_hat^2/a_shr^2 = {snr_hat2/a_shr**2:.2f} < {kappa_snr:.2f} -> FROZEN={triggers_branch2_freeze}!")
assert triggers_branch2_freeze, "Counterexample confirmed!"

print("\n=== 4. Lemma B & Theorem 2 Var(L_{k,a}) check ===")
n, d, m, J = 40, 8, 3, 10
X = rng.normal(size=(n, d))
B = np.linalg.qr(rng.normal(size=(d, m)))[0]
tau = 0.1
lmax = 0.9
# Construct overlapping non-uniform cells
cells = []
W_all = np.zeros((J, n))
for j in range(J):
    idx = rng.choice(n, size=rng.integers(8, 16), replace=False)
    w = rng.uniform(0.1, 1.0, size=len(idx))
    W_all[j, idx] = w
    cells.append((idx, w))

N_tot = W_all.sum()
w_dot = W_all.sum(axis=0)
mu_max = w_dot.max() / N_tot

M_mat = np.zeros((n, n))
rho_fast = 0.0
Q_a = np.zeros((n, n))
nu_bar = 0.0
g_max = 0.0
a_idx = 1
mu_j_vec = rng.normal(size=J)
L_vec = np.zeros(n)

for j, (idx, w) in enumerate(cells):
    Nj = w.sum()
    aj = w / Nj
    Wj = np.diag(aj)
    Xj = X[idx]
    muj = aj @ Xj
    Zj = (Xj - muj) @ B
    Gj = Zj.T @ Wj @ Zj + tau * np.eye(m)
    Gj_inv = np.linalg.inv(Gj)
    g_max = max(g_max, Gj_inv[a_idx, a_idx])
    Hj = np.outer(np.ones(len(idx)), aj) + Zj @ Gj_inv @ Zj.T @ Wj
    lev = np.diag(Hj)
    lev_tilde = np.minimum(lev, lmax)
    Dj = np.diag(aj / (1.0 - lev_tilde))
    Ej = np.zeros((len(idx), n))
    Ej[np.arange(len(idx)), idx] = 1.0
    M_mat += Nj * Ej.T @ (np.eye(len(idx)) - Hj).T @ Dj @ (np.eye(len(idx)) - Hj) @ Ej
    # Fast O(k_j m^2) trace
    s0 = np.sum(aj**2)
    s1 = (aj**2) @ Zj
    S2 = Zj.T @ np.diag(aj**2) @ Zj
    for ii in range(len(idx)):
        z = Zj[ii]
        rho_fast += Nj * (aj[ii] / (1.0 - lev_tilde[ii])) * (
            1.0 - 2.0 * lev[ii] + s0 + 2.0 * s1 @ Gj_inv @ z + z @ Gj_inv @ S2 @ Gj_inv @ z
        )
    # Q_a and L_vec
    v_ja = Gj_inv[:, a_idx]
    e_ja = np.zeros(n)
    e_ja[idx] = aj * (Zj @ v_ja)
    Q_a += (Nj / N_tot) * np.outer(e_ja, e_ja)
    nu_bar += (Nj / N_tot) * (Gj_inv @ S2 @ Gj_inv)[a_idx, a_idx]
    L_vec += (Nj / N_tot) * mu_j_vec[j] * e_ja

rho_fast /= N_tot
rho_exact = np.trace(M_mat) / N_tot
assert abs(rho_fast - rho_exact) < 1e-13, f"Trace mismatch: {rho_fast} vs {rho_exact}"
assert abs(np.trace(Q_a) - nu_bar) < 1e-13, "tr(Q_a) != nu_bar"
# Check PSD sandwich
B_upper = (g_max / N_tot) * np.diag(w_dot)
eigs_diff = np.linalg.eigvalsh(B_upper - Q_a)
assert eigs_diff.min() >= -1e-12, f"PSD sandwich failed: min eig {eigs_diff.min()}"
# Check Var(L_{k,a}) <= ||Q_a||_op * mu_bar^2
mu_bar2 = sum((W_all[j].sum() / N_tot) * mu_j_vec[j]**2 for j in range(J))
var_L = np.dot(L_vec, L_vec)
op_Q = np.linalg.norm(Q_a, 2)
assert var_L <= op_Q * mu_bar2 + 1e-12, f"Var(L) bound failed: {var_L} > {op_Q * mu_bar2}"
print("Lemma B & Theorem 2 Var(L) check: PASS")

print("\n=== 5. Lemma C: 2-term identity (rank-deficient), Polar chart Lipschitz ===")
# Rank-deficient A and A'
A = rng.normal(size=(10, 3))
A[:, 2] = A[:, 0]  # rank deficient!
Ap = rng.normal(size=(10, 3))
Ap[:, 1] = 0.0     # rank deficient!
tau = 0.05
G = A.T @ A + tau * np.eye(3)
Gp = Ap.T @ Ap + tau * np.eye(3)
PZ = A @ np.linalg.inv(G) @ A.T
PZp = Ap @ np.linalg.inv(Gp) @ Ap.T
rhs_2term = (np.eye(10) - PZp) @ (A - Ap) @ np.linalg.inv(G) @ A.T + Ap @ np.linalg.inv(Gp) @ (A - Ap).T @ (np.eye(10) - PZ)
assert np.linalg.norm(PZ - PZp - rhs_2term) < 1e-13, "2-term identity failed!"

# Polar chart Lipschitz: ||Y(E) - Y(E')||_F <= 2 ||E - E'||_F
Bstar = np.linalg.qr(rng.normal(size=(10, 3)))[0]
Bperp = np.linalg.qr(np.eye(10) - Bstar @ Bstar.T)[0][:, :7]
max_lip = 0.0
for _ in range(1000):
    E1 = Bperp @ rng.normal(size=(7, 3))
    E2 = Bperp @ rng.normal(size=(7, 3))
    if np.linalg.norm(E1, 2) > 1:
        E1 /= np.linalg.norm(E1, 2)
    if np.linalg.norm(E2, 2) > 1:
        E2 /= np.linalg.norm(E2, 2)
    def polar(E):
        M = np.eye(3) + E.T @ E
        w, v = np.linalg.eigh(M)
        Rinv = v @ np.diag(1.0 / np.sqrt(w)) @ v.T
        return (Bstar + E) @ Rinv
    Y1, Y2 = polar(E1), polar(E2)
    lip = np.linalg.norm(Y1 - Y2, 'fro') / np.linalg.norm(E1 - E2, 'fro')
    max_lip = max(max_lip, lip)
assert max_lip <= 2.0 + 1e-12
print(f"Lemma C 2-term & Polar Lipschitz: PASS (max Lip = {max_lip:.4f} <= 2)")

print("\n=== 6. Theorem 3 Step 1 snapping constant check (line 439) ===")
# Line 439 claims: 6 * (1/1024) * R_0 * r_ell <= (1/128) * (r_ell/2)^2
# With r_ell = 2 * R_0 (the smallest shell ell=1):
# LHS = (6/1024) * R_0 * (2 R_0) = (12/1024) R_0^2 = (3/256) R_0^2
# RHS = (1/128) * (R_0)^2 = (2/256) R_0^2
lhs_const = 6.0 / 1024.0 * 2.0
rhs_const = 1.0 / 128.0
print(f"Line 439 at ell=1 (r_1 = 2 R_0): LHS coeff = {lhs_const:.6f} > RHS coeff = {rhs_const:.6f} (FALSE inequality!)")
assert lhs_const > rhs_const, "Confirmed arithmetic slip on line 439!"

print("\n=== 7. Lemma D: Check Sigma_max dependence on X_perp ===")
# Demonstrate that Sigma_max = max_j ||Sigma_j||_op is NOT measurable wrt Z_star = X B_star
# (it varies with X_perp for fixed Z_star)
d, m = 15, 3
Bstar = np.eye(d)[:, :m]
Bperp = np.eye(d)[:, m:]
Zstar = rng.normal(size=(30, m))
sig_vals = []
for _ in range(5):
    Xperp = rng.normal(size=(30, d - m))
    X_full = Zstar @ Bstar.T + Xperp @ Bperp.T
    Xc = X_full - X_full.mean(axis=0, keepdims=True)
    Sig = (Xc.T @ Xc) / len(X_full)
    sig_vals.append(np.linalg.norm(Sig, 2))
print(f"Sigma_max across 5 draws of X_perp (fixed Z_star): {[round(v, 4) for v in sig_vals]}")
assert np.std(sig_vals) > 1e-3, "Sigma_max depends on X_perp!"
print("Confirmed: Sigma_max is random given Z_star (depends on X_perp).")
