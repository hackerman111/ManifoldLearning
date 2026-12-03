"""Adversarial verification & falsification script for Round 2 draft p3."""
import math
import numpy as np


def test_lemma_b_psd_sandwich(rng: np.random.Generator) -> None:
    """Test Lemma B(1): 0 <= P_{k,a} <= diag(s_{k,a}), trace, op, frob bounds.
    Includes rank-deficient Z_j, overlapping neighborhoods, unequal sizes, small tau_j.
    """
    max_psd_viol = 0.0
    max_tr_err = 0.0
    max_op_viol = 0.0
    max_frob_viol = 0.0

    for trial in range(40):
        n2 = int(rng.integers(15, 50))
        d = int(rng.integers(4, 12))
        m = int(rng.integers(1, min(5, d)))
        X = rng.standard_normal((n2, d))
        B, _ = np.linalg.qr(rng.standard_normal((d, m)))
        J = int(rng.integers(2, n2))
        tau = float(10.0 ** rng.uniform(-6, 0))

        # Construct overlapping weights, some rank-deficient neighborhoods (k_j <= m)
        W_mat = np.zeros((J, n2))
        for j in range(J):
            if trial % 4 == 0 and j == 0:
                kj = max(1, m - 1)  # rank-deficient local design
            else:
                kj = int(rng.integers(1, n2 + 1))
            idx = rng.choice(n2, size=kj, replace=False)
            W_mat[j, idx] = rng.uniform(0.05, 1.0, size=kj)

        N_j = W_mat.sum(axis=1)
        active = np.where(N_j > 0)[0]
        N_tot = N_j[active].sum()

        for a in range(m):
            U_rows = []
            s_vec = np.zeros(n2)
            nu_num = 0.0
            for j in active:
                idx = np.where(W_mat[j] > 0)[0]
                w = W_mat[j, idx]
                Nj = w.sum()
                aj = w / Nj
                Xj = X[idx]
                mu_j = aj @ Xj
                Zj = (Xj - mu_j) @ B  # (kj, m)
                Sigma_j = Zj.T @ (aj[:, None] * Zj)
                Gj = Sigma_j + tau * np.eye(m)
                Gj_inv = np.linalg.inv(Gj)
                v_ja = Gj_inv[:, a]
                q_ja = float(v_ja @ Sigma_j @ v_ja)
                # V_j[a,a] = sum_i a_ji^2 (v_ja^T z_ji)^2
                proj = Zj @ v_ja
                V_jaa = float(np.sum((aj ** 2) * (proj ** 2)))
                nu_num += Nj * V_jaa

                u = np.zeros(n2)
                u[idx] = aj * proj
                U_rows.append(math.sqrt(Nj) * u)
                s_vec[idx] += w * q_ja

            U = np.vstack(U_rows)
            P = U.T @ U
            nu_ka = nu_num / N_tot
            tr_P = float(np.trace(P))
            max_tr_err = max(max_tr_err, abs(tr_P - N_tot * nu_ka) / max(1e-15, N_tot * nu_ka))

            # Check 0 <= P <= diag(s_vec)
            eig_low = float(np.linalg.eigvalsh(P).min())
            eig_diff = float(np.linalg.eigvalsh(np.diag(s_vec) - P).min())
            max_psd_viol = max(max_psd_viol, -eig_low, -eig_diff)

            if nu_ka > 1e-14:
                zeta_op = float(s_vec.max() / (N_tot * nu_ka))
                zeta_F = min(float(np.linalg.norm(s_vec) / (N_tot * nu_ka)), math.sqrt(zeta_op))
                op_norm = float(np.linalg.norm(P, 2))
                frob_norm = float(np.linalg.norm(P, "fro"))
                max_op_viol = max(max_op_viol, op_norm / (N_tot * nu_ka) - zeta_op)
                max_frob_viol = max(max_frob_viol, frob_norm / (N_tot * nu_ka) - zeta_F)

    print(
        f"[Lemma B] max_tr_err={max_tr_err:.2e}, max_psd_viol={max_psd_viol:.2e}, "
        f"max_op_viol={max_op_viol:.2e}, max_frob_viol={max_frob_viol:.2e}"
    )
    assert max_tr_err < 1e-11
    assert max_psd_viol < 1e-10
    assert max_op_viol < 1e-10
    assert max_frob_viol < 1e-10


def test_theorem_1_algebra_and_edge_cases(rng: np.random.Generator) -> None:
    """Test Theorem 1(1)-(4) algebra on random & extremal realizations of event E_delta,
    including negative numerator in Theorem 1(2) lower bound and k >= k_min in Theorem 1(3).
    """
    for _ in range(500):
        K = int(rng.integers(0, 10))
        sigma2 = float(rng.uniform(0.01, 5.0))
        eta = rng.uniform(0.001, 0.25, size=K + 1)
        eta_max = float(eta.max())
        S_tilde = rng.uniform(0.0, 2.0, size=K + 1)
        if rng.random() < 0.2:
            S_tilde[0] = 0.0
        beta_star = float(S_tilde.min() / sigma2)
        c_minus = 1.0 - eta_max
        c_plus = 1.0 + eta_max + 1.25 * beta_star

        # Draw R_tilde inside Lemma A(1) bounds
        low_R = 0.75 * S_tilde + (1.0 - eta) * sigma2
        high_R = 1.25 * S_tilde + (1.0 + eta) * sigma2
        R_tilde = rng.uniform(low_R, high_R)
        sigma_hat2 = float(R_tilde.min())

        # Part 1: sandwich
        assert c_minus * sigma2 - 1e-12 <= sigma_hat2 <= c_plus * sigma2 + 1e-12

        # Part 2: SNR guard (including large xi so numerator can be negative)
        tau_snr = float(rng.uniform(0.1, 5.0))
        xi = rng.uniform(0.0, 3.0, size=K + 1)
        snr2 = rng.uniform(0.0, 20.0, size=K + 1)
        # E_hat / (sigma^2 nu) >= 0 and within Lemma B(2)
        low_E = np.maximum(0.0, 1.0 + 0.75 * snr2 - xi)
        high_E = 1.0 + 1.25 * snr2 + xi
        E_ratio = rng.uniform(low_E, high_E)
        F_hat = E_ratio * (sigma2 / sigma_hat2)

        for k in range(K + 1):
            tau_low = 0.8 * (c_minus * (1.0 + tau_snr) - 1.0 - xi[k])
            tau_high = (4.0 / 3.0) * (c_plus * (1.0 + tau_snr) - 1.0 + xi[k])
            if snr2[k] < tau_low - 1e-12:
                assert F_hat[k] < 1.0 + tau_snr + 1e-12
            if snr2[k] >= tau_high + 1e-12:
                assert F_hat[k] >= 1.0 + tau_snr - 1e-12

        # Parts 3 & 4
        K_snr = [k for k in range(K + 1) if F_hat[k] >= 1.0 + tau_snr]
        K_safe = K_snr if len(K_snr) > 0 else list(range(K + 1))
        k_min = min(K_safe, key=lambda r: R_tilde[r])

        def delta_tol(k: int, r: int) -> float:
            return 2.0 * sigma_hat2 * (eta[k] + eta[r])

        k_safe = min(k for k in K_safe if R_tilde[k] <= R_tilde[k_min] + delta_tol(k, k_min))

        # Part 3: check for all k < k' in K_safe
        for k in K_safe:
            for kp in K_safe:
                if k < kp and S_tilde[k] <= (4.0 / 15.0) * delta_tol(k, kp) + 1e-12:
                    assert R_tilde[k] <= R_tilde[kp] + delta_tol(k, kp) + 1e-12
            if S_tilde[k] <= (4.0 / 15.0) * delta_tol(k, k_min) + 1e-12:
                assert k_safe <= k

        # Part 4: oracle inequality
        rhs = (5.0 / 3.0) * min(S_tilde[r] for r in K_safe) + (8.0 / 3.0) * (1.0 + 2.0 * c_plus) * sigma2 * eta_max
        assert S_tilde[k_safe] <= rhs + 1e-11

    print("[Theorem 1] 500 adversarial trials on E_delta PASSED (Parts 1-4)")


def test_lemma_c_termination_boundary() -> None:
    """Test Lemma C(2) finite-step termination bound including boundary h_0 <= delta_min * delta_0^{beta/2}."""
    for h0 in [0.1, 0.5, 1.0, 2.5]:
        for a in [1.2, 1.5, 2.0]:
            for delta_min in [0.05, 0.5, 1.0]:
                for delta0 in [0.01, 0.1]:
                    for beta in [0.25, 0.5, 0.9]:
                        x = math.log(h0 / (delta_min * (delta0 ** (beta / 2.0)))) / math.log(a)
                        K_max = max(0, math.ceil(x)) + 1
                        h_K = h0 * (a ** (-K_max))
                        assert h_K < delta_min * (delta0 ** (beta / 2.0)), (
                            f"Failed at h0={h0}, a={a}, delta_min={delta_min}, K_max={K_max}"
                        )
    print("[Lemma C(2)] Boundary termination checks PASSED")


def test_lemma_d_recursion() -> None:
    """Test Lemma D: Regime I/III, global contraction on (0,1], monotonicity, small-kappa expansion."""
    beta = 0.5
    lam1, lam_m = 2.0, 0.1
    l_star = (lam_m / lam1) ** (beta / 2.0)
    cV, cK, v_max, sigma2, N_loc = 1.0, 0.2, 1.0, 0.09, 30.0
    h_reg3_max = math.sqrt(v_max * l_star / cK)

    def Phi(l: float, h: float) -> float:
        nu1 = cV / (N_loc * min(v_max, cK * h * h))
        num = cV / (N_loc * min(v_max, cK * h * h / l))
        return ((lam_m + sigma2 * num) / (lam1 + sigma2 * nu1)) ** (beta / 2.0)

    # Global contraction on u in (-10, 0] for h in Regime III
    h = 0.5 * h_reg3_max
    us = np.linspace(-10.0, 0.0, 500)
    vals = np.array([math.log(Phi(math.exp(u), h)) for u in us])
    slopes = np.diff(vals) / np.diff(us)
    assert slopes.min() >= -1e-12
    assert slopes.max() < beta / 2.0 + 1e-12

    # Monotonicity of l_eq(h) as h decreases in Regime III
    hs = np.linspace(0.01, h_reg3_max, 30)
    l_eqs = []
    for hh in hs:
        l = 0.5
        for _ in range(200):
            l = Phi(l, hh)
        assert l_star < l < 1.0
        l_eqs.append(l)
    assert np.all(np.diff(l_eqs) < 0), "l_eq(h) should be strictly decreasing in h!"
    assert l_eqs[0] > 0.99

    # Small-kappa uniform bound: (l_eq / l_star - 1) <= (beta / (2 - beta)) * eps for eps <= 1
    for eps_target in [1e-4, 1e-3, 1e-2, 1e-1, 0.5]:
        kappa = eps_target * lam_m / l_star
        l = l_star
        for _ in range(200):
            l = ((lam_m + kappa * l) / (lam1 + kappa)) ** (beta / 2.0)
        rel_err = l / l_star - 1.0
        assert 0.0 <= rel_err <= (beta / (2.0 - beta)) * eps_target + 1e-12

    print(
        f"[Lemma D] Global contraction max_slope={slopes.max():.4f} < {beta/2:.2f}, "
        f"monotonicity & small-kappa PASSED"
    )


def test_lemma_e_and_rank_deficiency_edge_case(rng: np.random.Generator) -> None:
    """Test Lemma E(1)-(2) exact formula vs Monte Carlo AND test rank-deficient S_star^perp edge case."""
    # Part 1: verify exact formula against MC
    d, m, M = 6, 2, 3
    ks = [8, 10, 9]
    ws = [0.6, 1.0, 0.8]
    sigma = 0.4
    gamma_m = 0.5
    B_star = np.eye(d, m)
    u = np.zeros(d)
    u[m] = 1.0

    cells = []
    for j in range(M):
        Xj = rng.standard_normal((ks[j], d))
        mu_j = Xj.mean(axis=0)
        Xc = Xj - mu_j
        Zj = Xc @ B_star
        Sigma_j = (Zj.T @ Zj) / ks[j]
        Hj = np.ones((ks[j], ks[j])) / ks[j] + (Zj @ np.linalg.inv(Sigma_j) @ Zj.T) / ks[j]
        vu = Xc @ u
        d_ju = float((vu @ (np.eye(ks[j]) - Hj) @ vu) / ks[j])
        V_jm = float((sigma ** 2 / ks[j]) * np.linalg.inv(Sigma_j)[m - 1, m - 1])
        snr_inv2 = V_jm / (gamma_m ** 2)
        cells.append((Xc, Zj, Sigma_j, Hj, vu, d_ju, snr_inv2, ks[j], ws[j]))

    # Theoretical Ratio(u)
    num = sum(( (k * w) ** 2 / k) * (gamma_m ** 2) * (1.0 + snr_inv2) * d_ju for (_, _, _, _, _, d_ju, snr_inv2, k, w) in cells)
    den = sum((k * w) * (gamma_m ** 2) * d_ju for (_, _, _, _, _, d_ju, _, k, w) in cells)
    ratio_theory = (sigma ** 2) * num / (den ** 2)

    # Monte Carlo directional derivative sum
    n_mc = 40000
    grads = np.zeros(n_mc)
    for (Xc, Zj, Sigma_j, Hj, vu, d_ju, snr_inv2, k, w) in cells:
        Nj = k * w
        eps = rng.normal(0.0, sigma, size=(n_mc, k))
        # L_{j,u}(eps) = (1/k) vu^T (I - H_j) eps
        proj_vu = (np.eye(k) - Hj) @ vu
        L_ju = (eps @ proj_vu) / k
        # eta_{j,m} = e_m^T Sigma_j^{-1} (1/k) Z_j^T eps
        e_m_vec = np.linalg.inv(Sigma_j)[m - 1] @ Zj.T / k
        eta_jm = eps @ e_m_vec
        grads += -2.0 * Nj * (gamma_m + eta_jm) * L_ju

    curv_total = 2.0 * den
    ratio_mc = float(np.var(grads) / (curv_total ** 2))
    rel_err = abs(ratio_mc - ratio_theory) / ratio_theory
    print(f"[Lemma E(1)] theory={ratio_theory:.6f}, mc={ratio_mc:.6f}, rel_err={rel_err:.4f}")
    assert rel_err < 0.03

    # Edge case check: rank-deficient sum_j k_j Sigma_{j, perp | Z} on S_star^perp
    # Take d=10, m=2 (d-m=8), M=1, k_1=5 >= m+2=4.
    # Rank of (I - H_1) is k_1 - m - 1 = 2 < d - m = 8!
    d2, m2, k1 = 10, 2, 5
    X1 = rng.standard_normal((k1, d2))
    Xc1 = X1 - X1.mean(axis=0)
    B2 = np.eye(d2, m2)
    Z1 = Xc1 @ B2
    S1 = (Z1.T @ Z1) / k1
    H1 = np.ones((k1, k1)) / k1 + (Z1 @ np.linalg.inv(S1) @ Z1.T) / k1
    Xperp = (np.eye(k1) - H1) @ Xc1[:, m2:]  # (5, 8), rank <= 2
    Sigma_perp = (Xperp.T @ Xperp) / k1  # (8, 8), rank <= 2
    eigs = np.linalg.eigvalsh(Sigma_perp)
    assert eigs.max() > 1e-6 and abs(eigs.min()) < 1e-12
    print(
        f"[Lemma E(2) Edge Case] d-m={d2-m2}, k1-m-1={k1-m2-1}: "
        f"d_bar_max={eigs.max():.4f} > 0, but d_bar_min={eigs.min():.2e} == 0 => 0/0 in Ratio(u_r)!"
    )


def test_remark_geometric_mean() -> None:
    """Verify arithmetic error in the parenthetical remark on Line 406."""
    sigma, gamma_m, n_tot, N_loc, d_minus_m = 0.3, 0.35, 1000.0, 30.0, 22.0
    var_doubling = (sigma ** 2) / (N_loc * (gamma_m ** 2))
    newton_breakdown = (sigma ** 4 * d_minus_m) / (n_tot * N_loc * (gamma_m ** 4))
    assouad_rate = (sigma ** 2 * d_minus_m) / (n_tot * (gamma_m ** 2))
    swap_scale = (sigma ** 2 / (gamma_m ** 2)) * math.sqrt(d_minus_m / (n_tot * N_loc))

    gm_vd_nb = math.sqrt(var_doubling * newton_breakdown)
    gm_vd_assouad = math.sqrt(var_doubling * assouad_rate)
    print(
        f"[Line 406 Remark] swap_scale={swap_scale:.6f}, "
        f"GM(var_doubling, newton_breakdown)={gm_vd_nb:.6f} (DIFF!), "
        f"GM(var_doubling, assouad_rate)={gm_vd_assouad:.6f} (EXACT!)"
    )
    assert abs(swap_scale - gm_vd_assouad) < 1e-15
    assert abs(swap_scale - gm_vd_nb) / swap_scale > 0.1


if __name__ == "__main__":
    rng = np.random.default_rng(2026)
    test_lemma_b_psd_sandwich(rng)
    test_theorem_1_algebra_and_edge_cases(rng)
    test_lemma_c_termination_boundary()
    test_lemma_d_recursion()
    test_lemma_e_and_rank_deficiency_edge_case(rng)
    test_remark_geometric_mean()
    print("ALL VERIFICATION CHECKS COMPLETED.")
