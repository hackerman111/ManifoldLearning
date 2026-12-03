"""Adversarial verification script for Round 1 draft p3."""
import numpy as np

rng = np.random.default_rng(42)

print("=== 1. Verify Lemma A (PSD sandwich, Fact 4 identity, lower bound) ===")
n, d, m = 40, 6, 2
X = rng.normal(size=(n, d))
Y, _ = np.linalg.qr(rng.normal(size=(d, m)))
ell_max = 0.85
tau = 1e-2

# Build random neighborhoods with positive weights
J = 15
M_k = np.zeros((n, n))
w_dot = np.zeros(n)
N_tot = 0.0
rho_fact4_num = 0.0
lb_num = 0.0
M_k0 = np.zeros((n, n))
ell_max_seen = 0.0

for j in range(J):
    idx = rng.choice(n, size=10, replace=False)
    w = rng.uniform(0.1, 2.0, size=10)
    Nj = w.sum()
    a = w / Nj
    Xj = X[idx]
    mu = a @ Xj
    Zj = (Xj - mu) @ Y
    Gj = Zj.T @ (a[:, None] * Zj) + tau * np.eye(m)
    Gj_inv = np.linalg.inv(Gj)
    Wj = np.diag(a)
    Hj = np.outer(np.ones(10), a) + Zj @ Gj_inv @ Zj.T @ Wj
    ell = np.diag(Hj)
    ell_tilde = np.minimum(ell, ell_max)
    ell_max_seen = max(ell_max_seen, ell.max())
    Dj = np.diag(a / (1.0 - ell_tilde))

    E = np.zeros((10, n))
    E[np.arange(10), idx] = 1.0
    I = np.eye(10)
    M_k += Nj * E.T @ (I - Hj).T @ Dj @ (I - Hj) @ E
    H0 = np.outer(np.ones(10), a)
    M_k0 += Nj * E.T @ (I - H0).T @ Wj @ (I - H0) @ E
    w_dot[idx] += w
    N_tot += Nj

    # Fact 4 3-term formula
    term1 = -np.sum(a * (ell - ell_tilde) / (1.0 - ell_tilde))
    Ginv_z = Zj @ Gj_inv
    term2 = -tau * np.sum((a ** 2) * np.sum(Ginv_z ** 2, axis=1))
    row_sq_sum = np.sum(Hj ** 2, axis=1)
    term3 = np.sum(a * (ell_tilde / (1.0 - ell_tilde)) * (row_sq_sum - ell))
    rho_fact4_num += Nj * (1.0 + term1 + term2 + term3)
    lb_num += Nj * max(0.0, 1.0 - np.sum(a * ell)) ** 2

eig_min = np.linalg.eigvalsh(M_k).min()
upper_mat = (1.0 / (1.0 - ell_max)) * np.diag(w_dot)
eig_diff_min = np.linalg.eigvalsh(upper_mat - M_k).min()
rho_tr = np.trace(M_k) / N_tot
rho_f4 = rho_fact4_num / N_tot
rho_lb = lb_num / N_tot
print(f"min eig(M_k) = {eig_min:.2e}, min eig(upper - M_k) = {eig_diff_min:.2e}")
print(f"|rho_tr - rho_f4| = {abs(rho_tr - rho_f4):.2e}, rho_tr={rho_tr:.4f} >= lb={rho_lb:.4f}")
assert eig_min > -1e-12 and eig_diff_min > -1e-12
assert abs(rho_tr - rho_f4) < 1e-12
assert rho_tr >= rho_lb - 1e-12

print("\n=== 2. Counterexample to Lemma B(2) stated Frobenius bound ===")
# Construct imbalanced observation weights w_dot where mu_max >> 1/n_eff.
# Have 1 hub point (i=0) that gets huge weight in a few centers or many centers,
# and check ||Delta M_k||_F vs 2 * sqrt(bar_ell) * N_tot / ((1-ell_max) * sqrt(n_eff)).
best_ratio = 0.0
for trial in range(200):
    n2 = 60
    # 1 hub point i=0 with large leverage in 1 center, plus many balanced centers
    # Actually make J=50 disjoint-ish centers of size 4, where center 0 has huge N_0,
    # Wait: if N_0 is huge, n_eff shrinks too! Let's test both imbalanced N_j and overlapping hub.
    # Try: hub point i=0 is in ALL centers with tiny weight a_{j,0}, OR hub is in M centers with high leverage.
    M_hub = 30
    k_sz = 5
    X2 = rng.normal(size=(n2, 4))
    X2[0] = np.array([10.0, 0.0, 0.0, 0.0])  # outlier hub
    Y2 = np.eye(4, 2)
    tau2 = 1e-6
    ell_max2 = 0.9
    M_k2 = np.zeros((n2, n2))
    M_k02 = np.zeros((n2, n2))
    w_dot2 = np.zeros(n2)
    N_tot2 = 0.0
    bar_ell2 = 0.0
    for j in range(M_hub):
        others = rng.choice(np.arange(1, n2), size=k_sz - 1, replace=False)
        idx = np.concatenate(([0], others))
        a = np.array([0.05] + [(0.95) / (k_sz - 1)] * (k_sz - 1))
        Nj = 1.0
        Xj = X2[idx]
        mu = a @ Xj
        Zj = (Xj - mu) @ Y2
        Gj = Zj.T @ (a[:, None] * Zj) + tau2 * np.eye(2)
        Hj = np.outer(np.ones(k_sz), a) + Zj @ np.linalg.inv(Gj) @ Zj.T @ np.diag(a)
        ell = np.diag(Hj)
        bar_ell2 = max(bar_ell2, min(ell.max(), 1.0))
        ell_tilde = np.minimum(ell, ell_max2)
        Dj = np.diag(a / (1.0 - ell_tilde))
        E = np.zeros((k_sz, n2))
        E[np.arange(k_sz), idx] = 1.0
        I = np.eye(k_sz)
        M_k2 += Nj * E.T @ (I - Hj).T @ Dj @ (I - Hj) @ E
        H0 = np.outer(np.ones(k_sz), a)
        M_k02 += Nj * E.T @ (I - H0).T @ np.diag(a) @ (I - H0) @ E
        w_dot2[idx] += Nj * a
        N_tot2 += Nj
    dM = M_k2 - M_k02
    n_eff2 = (N_tot2 ** 2) / np.sum(w_dot2 ** 2)
    stated_rhs = 2.0 * np.sqrt(bar_ell2) * N_tot2 / ((1.0 - ell_max2) * np.sqrt(n_eff2))
    lhs = np.linalg.norm(dM, "fro")
    best_ratio = max(best_ratio, lhs / stated_rhs)
print(f"Max ratio ||Delta M||_F / stated_RHS (random trials) = {best_ratio:.4f}")

# Try an explicit extreme construction: ell_max -> 0 (so 1/(1-ell_max) ~ 1),
# bar_ell small, and overlapping centers sharing the same rank-1 subspace!
# Suppose n=1000, m=1. Every center j=1..1000 has size k=1000 (all points), uniform weights a_{ji}=1/n,
# Wait: then bar_ell = 2/n, M_{k,1} = N_tot * W^{1/2} P_Z W^{1/2}, ||M_{k,1}||_F = N_tot * (1/n) * sqrt(1) = N_tot/n.
# Stated RHS = 2 * sqrt(2/n) * N_tot / sqrt(n) = 2*sqrt(2) * N_tot / n. That's fine.
# What if M_{k,1} has rank 1 with large operator norm?
# For M_{k,1} = sum_j N_j E_j^T W_j^{1/2} P_{Z,j} W_j^{1/2} E_j:
# Suppose 1000 centers ALL have the same 100 points, wait then n_eff = 100, bar_ell = 2/100,
# ||M_{k,1}||_F = N_tot / 100, stated RHS = 2 * sqrt(2/100) * N_tot / sqrt(100) = 2*sqrt(2) * N_tot / 100.
# What if the 1000 centers have DIFFERENT sets of points, EXCEPT all centers share the SAME 1 point i=0 with tiny weight a_{j,0} = eps,
# AND i=0 is a massive outlier so P_{Z,j} puts leverage ~ 1 on i=0?
# Wait: then bar_ell ~ 1 (not small).
# So for bar_ell small, every [P_{Z,j}]_{ii} <= bar_ell, so [B_{1,j}]_{ii} <= 2 a_{ji} bar_ell.
# Wait: what is ||B_{1,j}||_F? Since B_{1,j} = W_j^{1/2} (2 P_Z - P_Z^2) W_j^{1/2},
# if all a_{ji} = 1/k, then B_{1,j} has Frobenius norm ~ (1/k) * sqrt(m) = sqrt(m)/k.
# Meanwhile bar_ell = (m+1)/k.
# Now take C = 1000 identical centers on the SAME k points, PLUS n - k = 100000 isolated centers of size k with weight 1 each!
# Wait: let's compute!
# Group A: M_A centers, all on the same k points {0..k-1}, each with N_j = 1, a_{ji} = 1/k.
# Group B: M_B disjoint centers of size k on points {k..k+M_B*k-1}, each with N_j = 1, a_{ji} = 1/k.
# Let's test if ||Delta M||_F can exceed stated_RHS in this two-group construction!
k_sz = 100
M_A = 100
M_B = 10000
# For Group A: total mass M_A on k points -> w_dot_i = M_A / k for i in Group A.
# B_{1} summed over Group A is M_A * (1/k) * P_Z (with m=1, P_Z rank 1, ||P_Z||_F = 1), so ||M_{1,A}||_F = M_A / k.
# For Group B: M_B disjoint blocks, each has ||block||_F = 1/k, so ||M_{1,B}||_F = sqrt(M_B) / k.
# Total ||M_1||_F = sqrt((M_A/k)^2 + M_B / k^2) = sqrt(M_A^2 + M_B) / k.
# Total N_tot = M_A + M_B.
# sum(w_dot^2) = k * (M_A / k)^2 + (M_B * k) * (1 / k)^2 = (M_A^2 + M_B) / k.
# So N_tot / sqrt(n_eff) = sqrt(sum(w_dot^2)) = sqrt((M_A^2 + M_B) / k)!
# Wait: then ||M_1||_F / (N_tot / sqrt(n_eff)) = 1 / sqrt(k), while sqrt(bar_ell) = sqrt((m+1)/k)!
# Aha! What if Group A has m=10 (so ||P_Z||_F = sqrt(10)), bar_ell = 11/k? Still sqrt(10/k) vs sqrt(11/k).
# What if in Group A, ell_max = 0.02 (very close to 0), and m=1, wait: 2*sqrt(bar_ell) has factor 2!
# In the above, ||M_1||_F <= (N_tot / sqrt(n_eff)) * sqrt(bar_ell) ALWAYS?
# Wait: what if we use B_1 = W^{1/2} (2 P_Z - P_Z^2) W^{1/2} where 2 P_Z - P_Z^2 = P_Z (when tau=0)!
# Wait: when tau=0, P_Z is a projection so 2 P_Z - P_Z^2 = P_Z!
# Let's check if ||M_1||_F <= sqrt(bar_ell) * ||w_dot||_2 is actually true or false when centers overlap NON-identically!
print("Testing overlapping non-identical centers for Lemma B(2)...")
# Actually, M_1 = sum_j N_j W_j^{1/2} P_{Z,j} W_j^{1/2}.
# Its Frobenius norm squared is sum_{j,l} N_j N_l tr(W_j^{1/2} P_j W_j^{1/2} W_l^{1/2} P_l W_l^{1/2}).
# Since P_j <= I, this is <= sum_{j,l} N_j N_l tr(W_j W_l) = ||w_dot||_2^2, without sqrt(bar_ell)!
# Can tr(W_j^{1/2} P_j W_j^{1/2} W_l^{1/2} P_l W_l^{1/2}) be larger than bar_ell * tr(W_j W_l)?
# YES! Take P_j = u u^T where u = (1/sqrt(k)) * 1_S (rank 1).
# Then [W_j^{1/2} P_j W_j^{1/2}]_{ab} = (1/k^2) for a, b in S.
# If j and l have the SAME set S: tr((1/k^2 11^T)^2) = (1/k^4) * k^2 = 1/k^2.
# Meanwhile tr(W_j W_l) = k * (1/k^2) = 1/k. Ratio = 1/k = bar_ell!
# Wait: what if j and l overlap on ONLY 1 point? Then tr(W_j W_l) = 1/k^2, and tr(B_j B_l) = 1/k^4, ratio = 1/k^2!
# So in fact ||M_{k,1}||_F <= sqrt(bar_ell) * ||w_dot||_2 might be close to true, EXCEPT the prover DID NOT PROVE IT!
# Let's check with random PSD optimization or unbalanced weights a_{ji}!
# Wait: in the proof, the prover proved ||M_{k,1}||_F <= 2 * sqrt(bar_ell * mu_max) * N_tot (NOT 1/sqrt(n_eff)).

print("\n=== 3. Counterexample to Lemma B(3) third display (L93) ===")
# Construct two steps k and r with IDENTICAL observation weights w_dot^(k)/N_tot^(k) = w_dot^(r)/N_tot^(r) = (1/n) * 1,
# so omega_{k,r} = 0 and mu_max^(k) = mu_max^(r) = 1/n!
# Step k: 1 global cluster of size n (or n/100 clusters of size 100)
# Step r: n/2 disjoint clusters of size 2
for n3 in [100, 400, 1600]:
    # Step k: all points in 1 cluster of size n3, uniform weights
    # M_k^(0) / N_tot^(k) = (1/n3) I - (1/n3^2) 1 1^T
    # Step r: n3/2 disjoint clusters of size 2, uniform weights
    # M_r^(0) / N_tot^(r) = (1/n3) I - (1/n3) * block_diag((1/2) 1_2 1_2^T)
    Mk0_norm = (1.0 / n3) * np.eye(n3) - (1.0 / (n3 ** 2)) * np.ones((n3, n3))
    R_r = np.zeros((n3, n3))
    for b in range(n3 // 2):
        R_r[2*b:2*b+2, 2*b:2*b+2] = 0.5 / n3
    Mr0_norm = (1.0 / n3) * np.eye(n3) - R_r
    diff_M = Mk0_norm - Mr0_norm
    frob = np.linalg.norm(diff_M, "fro")
    op = np.linalg.norm(diff_M, 2)
    omega_kr = 0.0
    mu_max_k = 1.0 / n3
    mu_max_r = 1.0 / n3
    # Theoretical std of eps^T diff_M eps for eps ~ N(0, I) is sqrt(2) * frob
    std_true = np.sqrt(2.0) * frob
    rhs_scale = omega_kr + (mu_max_k + mu_max_r)  # ignoring log factor
    print(f"n={n3:4d}: omega_kr={omega_kr:.1f}, ||diff_M||_F={frob:.5f} (Theta(1/sqrt(n))), "
          f"std={std_true:.5f}, mu_max_k+mu_max_r={rhs_scale:.5f} (Theta(1/n)), "
          f"ratio std/(mu_k+mu_r) = {std_true/rhs_scale:.2f} (~ sqrt(n)/2)")

print("\n=== 4. Verify Lemma C arithmetic bug and Theorem 1(3) rho-ratio bias ===")
eta_max = 0.25
val = (9.0 / 8.0) * ((1.0 + eta_max) + 1.5 * 0.25)
print(f"Lemma C upper bound at eta_max=1/4: {val:.6f} (117/64 = {117/64:.6f}) > 7/4 = {7/4:.6f}!")
assert val > 7.0 / 4.0

print("\n=== 5. Verify Lemma D(2) breakdown when h_perp >= 1 ===")
# Under X ~ N(0, I_d), E[K(u)] for Epanechnikov K(t) = (1 - t)_+ where t = ||B^T(X-c)||^2/h^2 + alpha^2 ||(I-P)(X-c)||^2/h^2
d5, m5 = 25, 3
n5 = 1000
N_loc5 = 30.0
# Sample X_i - c_j ~ N(0, 2 I_d)
S_par = np.sum(rng.normal(scale=np.sqrt(2.0), size=(200000, m5)) ** 2, axis=1)
S_perp = np.sum(rng.normal(scale=np.sqrt(2.0), size=(200000, d5 - m5)) ** 2, axis=1)
for h5 in [2.0, 1.0, 0.7, 0.5]:
    # Bisection for alpha in [0, 1] such that 1 + (n5 - 1) * E[K] = N_loc5
    def mean_mass(alpha):
        u = S_par / (h5 ** 2) + (alpha ** 2) * S_perp / (h5 ** 2)
        return 1.0 + (n5 - 1) * np.mean(np.maximum(0.0, 1.0 - u))
    m0 = mean_mass(0.0)
    m1 = mean_mass(1.0)
    if m0 < N_loc5:
        print(f"h={h5:.2f}: infeasible (E[N(0)]={m0:.2f} < {N_loc5})")
        continue
    lo, hi = 0.0, 1.0
    for _ in range(40):
        mid = 0.5 * (lo + hi)
        if mean_mass(mid) > N_loc5:
            lo = mid
        else:
            hi = mid
    alpha5 = 0.5 * (lo + hi)
    h_perp5 = h5 / alpha5 if alpha5 > 0 else np.inf
    print(f"h={h5:.2f}: alpha={alpha5:.4f}, h_perp=h/alpha={h_perp5:.3f} (NOT << 1!), E[N(0)]={m0:.1f}")

print("\n=== 6. Verify Lemma E contraction and monotonicity ===")
lam1, lam_m = 1.0, 0.05
beta = 0.5
cV, cK, Nloc, sigma2 = 1.0, 1.0, 30.0, 0.09
ell_star = (lam_m / lam1) ** (beta / 2.0)

def Phi(ell, h):
    nu_m = cV / (Nloc * min(1.0, cK * h * h / ell))
    nu_1 = cV / (Nloc * min(1.0, cK * h * h))
    return ((lam_m + sigma2 * nu_m) / (lam1 + sigma2 * nu_1)) ** (beta / 2.0)

eqs = []
for h in [2.0, 1.0, 0.5, 0.2, 0.05, 0.01]:
    ell = 0.5
    for _ in range(100):
        ell = Phi(ell, h)
    eqs.append((h, ell))
    assert ell >= ell_star - 1e-12 and ell <= 1.0 + 1e-12
print("Lemma E fixed points (h, ell_eq):", [(h, round(e, 4)) for h, e in eqs])
print(f"ell_star = {ell_star:.4f}, limit as h->0 = {eqs[-1][1]:.4f}")
