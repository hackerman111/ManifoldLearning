"""Adversarial verification script for Round 1 draft p1."""
import math
import numpy as np

rng = np.random.default_rng(2026)


def epanechnikov(t: np.ndarray) -> np.ndarray:
    return np.maximum(1.0 - t * t, 0.0)


def check_lemma_d3_counterexample():
    """Test Lemma D(3): E[K(t)^2 Delta_m^2] / (E[K(t)] E[K(t) Delta_m^2]) as h -> 0."""
    print("=== Counterexample Check: Lemma D(3) ===")
    m = 3
    target = 2.0 * (m + 4) / (m + 10)  # 14/13 ~= 1.076923
    c_m = 4.0 / ((m + 4) * (2**m) * math.gamma(m / 2.0 + 1.0))
    n_mc = 400_000
    Z = rng.standard_normal((n_mc, m))
    delta = math.sqrt(2.0) * Z  # X - c_j ~ N(0, 2 I_m)

    for h in [1.0, 0.5, 0.25]:
        t = np.sum(delta**2, axis=1) / (h**2)
        w = epanechnikov(t)
        e_k = np.mean(w)
        e_k_dm2 = np.mean(w * delta[:, -1] ** 2)
        e_k2_dm2 = np.mean((w**2) * delta[:, -1] ** 2)
        p_supp = np.mean(t < 1.0)

        ratio_as_written = e_k2_dm2 / (e_k * e_k_dm2)
        ratio_with_p_supp = p_supp * ratio_as_written
        ratio_var_factor = e_k2_dm2 / e_k_dm2  # actual ratio V_{j,m} / (sigma^2 / (N_j Sigma_{j,mm}))
        print(
            f"h={h:4.2f} | as_written={ratio_as_written:8.3f} (diverges ~ h^-m) "
            f"| with P(t<1)={ratio_with_p_supp:6.4f} (target {target:.4f}) "
            f"| E[K^2 d^2]/E[K d^2]={ratio_var_factor:6.4f} (limit {8/(m+10):.4f})"
        )


def check_theorem1_part2_counterexample():
    """Counterexample to Theorem 1(2): h_k < h_crit,m does NOT force Var(T_2) > Var(T_1)."""
    print("\n=== Counterexample Check: Theorem 1(2) (SNR_j,m^2 > 1 when h_k < h_crit,m) ===")
    # Take m=3, d=10, linear link g(z) = z_1 + z_2 + gamma_3 z_3 so lambda_3 = gamma_3^2, rho=0.
    # Choose parameters so h_k = 0.90 * h_crit,3 (strictly below h_crit,3).
    m = 3
    d = 10
    sigma = 0.3
    gamma3 = 0.25
    lam3 = gamma3**2
    ell = np.array([1.0, 1.0, 1.0])
    kappa_m = (m + 4) / ((m + 2) * (m + 6))  # 7/45
    N_loc = 50.0
    h_crit = math.sqrt((ell[-1] / kappa_m) * (sigma**2 / (N_loc * lam3)))
    h_k = 0.90 * h_crit  # strictly below h_crit!
    # Pick n large enough so N_j at c_j = 0 is close to N_loc (or pick exact N_j = N_loc by scaling).
    # In fact, even if N_j == N_loc exactly at a center c_j = 0, because K(t)=(1-t^2)_+ has w^2 <= w,
    # E[K^2 d^2]/E[K d^2] ~= 8/13 = 0.615 < 1, so SNR_{j,3}^2 can be > 1!
    c_m = 4.0 / ((m + 4) * (2**m) * math.gamma(m / 2.0 + 1.0))
    # Expected mass at alpha=0 for random center is ~ 1 + (n-1)*C_m*h^m
    # Choose n so expected mass is N_loc
    n = int(round(1 + (N_loc - 1) / (c_m * h_k**m)))
    print(f"m={m}, sigma={sigma}, lam3={lam3:.4f}, N_loc={N_loc}, h_crit={h_crit:.4f}, h_k={h_k:.4f} < h_crit, n={n}")

    # Evaluate exact conditional SNR_{j,3}^2 and Var(T_2)/Var(T_1) at a typical center c_j = 0
    # with alpha_k = 0 and N_j ~= N_loc (use a single realization with exact c_j = 0).
    X = rng.standard_normal((n, d))
    B_star = np.eye(d, m)
    # Center at origin (typical high-density center) AND also check median over 50 random centers
    snr2_list = []
    ratio_t2_t1_list = []
    N_list = []
    u = np.zeros(d)
    u[m] = 1.0  # orthogonal unit vector

    for j in range(min(n, 200)):
        c_j = X[j]
        diff = X - c_j
        Z_proj = diff @ B_star
        t = np.sum((Z_proj**2) * ell[None, :], axis=1) / (h_k**2)
        w = epanechnikov(t)
        idx = np.where(w > 0)[0]
        N_j = np.sum(w[idx])
        if len(idx) < m + 3 or N_j <= 0:
            continue
        a = w[idx] / N_j
        X_sub = X[idx]
        mu_j = a @ X_sub
        Xc = X_sub - mu_j
        Zj = Xc @ B_star
        Sig = Zj.T @ (a[:, None] * Zj)
        if np.linalg.cond(Sig) > 1e8:
            continue
        Sig_inv = np.linalg.inv(Sig)
        v3 = Sig_inv[:, m - 1]
        # Exact V_{j,3}
        V_j3 = sigma**2 * np.sum((a**2) * ((Zj @ v3) ** 2))
        snr2 = lam3 / V_j3
        # Exact Var(T_2) / Var(T_1) from Lemma E
        H = np.outer(np.ones(len(idx)), a) + Zj @ Sig_inv @ Zj.T @ np.diag(a)
        I_minus_H = np.eye(len(idx)) - H
        v_u = Xc @ u
        # L_{j,u}(eps) = a^T (I - H) eps * ... wait: L = (v_u^T diag(a) (I-H)) eps
        vec_L = (v_u * a) @ I_minus_H
        vec_eta = v3 @ Zj.T @ np.diag(a)
        var_L = sigma**2 * np.dot(vec_L, vec_L)
        var_eta = sigma**2 * np.dot(vec_eta, vec_eta)
        cov_eta_L = sigma**2 * np.dot(vec_eta, vec_L)
        if var_L <= 1e-15:
            continue
        var_T1 = 4 * (N_j**2) * lam3 * var_L
        var_T2 = 4 * (N_j**2) * (var_eta * var_L + cov_eta_L**2)
        ratio = var_T2 / var_T1
        snr2_list.append(snr2)
        ratio_t2_t1_list.append(ratio)
        N_list.append(N_j)

    snr2_arr = np.array(snr2_list)
    ratio_arr = np.array(ratio_t2_t1_list)
    N_arr = np.array(N_list)
    frac_t2_lt_t1 = np.mean(ratio_arr < 1.0)
    print(f"Empirical mean N_j = {np.mean(N_arr):.2f} (target {N_loc})")
    print(f"Population upper bound on SNR_bar^2 = {(N_loc * lam3 / sigma**2) * kappa_m * (h_k**2 / ell[-1]):.4f} < 1")
    print(f"Fraction of centers with Var(T_2) < Var(T_1) (violating 'forces Var(T_2) > Var(T_1)'): {frac_t2_lt_t1:.3f}")
    print(f"Median SNR_{{j,3}}^2 = {np.median(snr2_arr):.3f}, Median Var(T_2)/Var(T_1) = {np.median(ratio_arr):.3f}")
    print(f"Min Var(T_2)/Var(T_1) = {np.min(ratio_arr):.3f} (at N_j = {N_arr[np.argmin(ratio_arr)]:.1f})")


def check_edge_cases_lemmas_bc():
    """Check strict inequality edge cases in Lemmas B and C."""
    print("\n=== Edge-Case Checks: Lemmas B & C ===")
    # Edge case 1: k_j = 1, tau_j > 0 => Sigma_j = 0, lambda_min(Sigma_j) = 0
    # Lemma C(3) line 199 claims v^T Sigma v > (lambda_min / (lambda_min + tau)) * (ell / (h^2 + tau ell))
    # Here LHS = 0, RHS = 0, so strict '>' fails (0 > 0 is False).
    lhs, rhs = 0.0, 0.0
    print(f"Lemma C(3) line 199 at singular Sigma_j (k_j=1, tau>0): LHS={lhs}, RHS={rhs}, LHS > RHS is {lhs > rhs}")
    # Lemma C(2) line 185: denominator sum_i (v^T z_ji)^2 = 0 when k_j = 1 => 0/0 undefined.
    print("Lemma C(2) line 185 at k_j=1: denominator is 0 (0/0).")
    # Lemma B(2) lines 138, 143: when L_2 = 0 (linear g), RHS = 0, LHS = 0 => strict '<' fails (0 < 0 is False).
    print("Lemma B(2) lines 138, 143 at L_2=0: LHS=0, RHS=0, strict '<' fails.")


if __name__ == "__main__":
    check_lemma_d3_counterexample()
    check_theorem1_part2_counterexample()
    check_edge_cases_lemmas_bc()
