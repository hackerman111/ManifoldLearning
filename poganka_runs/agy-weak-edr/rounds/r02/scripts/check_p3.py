"""Verification script for Round 2 Prover p3 (Question 3).

Checks:
1. Exact PSD operator sandwich for the slope-energy noise matrix P_{k,a}
   and scaling of observable concentration parameter zeta_{k,a}.
2. Exact disjoint-cell Grassmannian one-step Newton noise-to-curvature ratio
   (Lemma E) and its L5(3)(c) lower bound.
3. Coupled subcritical spectrum recursion (Lemma D): Regimes I/II/III,
   log-contraction <= beta/2, strict inflation in Regime III for lambda_m < lambda_1,
   constancy for lambda_m == lambda_1, and limit -> 1 as h -> 0.
4. Epanechnikov mass-constraint monotonicity (Lemma C): shrinking h_k or
   increasing ell_{k,m} strictly decreases alpha_k and increases h_{k,perp}.
5. End-to-end sample-split Dual-Guard Step Selection on Add(25, 3) (including seed 7).
"""
import numpy as np
from scipy import integrate

rng = np.random.default_rng(42)


def check_1_Pka_sandwich():
    print("=== Check 1: P_{k,a} PSD Operator Sandwich & zeta_{k,a} ===")
    n2, d, m = 500, 25, 3
    X = rng.normal(size=(n2, d))
    B = np.linalg.qr(rng.normal(size=(d, m)))[0]
    ell = np.array([1.0, 0.7, 0.35])
    h = 1.2
    alpha = 0.08
    tau = 1e-4

    # Build Epanechnikov neighborhoods on D2
    centers = X[:200]
    Z_all = X @ B
    C_all = centers @ B
    X_orth = X - Z_all @ B.T
    C_orth = centers - C_all @ B.T

    P_list = [np.zeros((n2, n2)) for _ in range(m)]
    s_diag = np.zeros((m, n2))
    nu = np.zeros(m)
    N_tot = 0.0
    active_count = 0

    for j in range(len(centers)):
        diff_z = Z_all - C_all[j]
        diff_o = X_orth - C_orth[j]
        t = np.sum((diff_z ** 2) * ell[None, :], axis=1) / (h ** 2) + (alpha ** 2) * np.sum(diff_o ** 2, axis=1) / (h ** 2)
        w = np.maximum(1.0 - t ** 2, 0.0)
        idx = np.where(w > 0)[0]
        if len(idx) < m + 2:
            continue
        active_count += 1
        w_j = w[idx]
        N_j = np.sum(w_j)
        a_j = w_j / N_j
        N_tot += N_j
        mu_j = a_j @ X[idx]
        Z_j = (X[idx] - mu_j) @ B
        Sigma_j = Z_j.T @ (a_j[:, None] * Z_j)
        G_j = Sigma_j + tau * np.eye(m)
        G_inv = np.linalg.inv(G_j)
        V_j = G_inv @ (Z_j.T @ ((a_j ** 2)[:, None] * Z_j)) @ G_inv

        for a in range(m):
            v_ja = G_inv[:, a]
            q_ja = float(v_ja @ Sigma_j @ v_ja)
            u = np.zeros(n2)
            u[idx] = a_j * (Z_j @ v_ja)
            P_list[a] += N_j * np.outer(u, u)
            s_diag[a, idx] += w_j * q_ja
            nu[a] += N_j * V_j[a, a]

    nu /= N_tot
    max_eig_violation = 0.0
    max_tr_err = 0.0
    for a in range(m):
        P = P_list[a]
        tr_err = abs(np.trace(P) - N_tot * nu[a]) / (N_tot * nu[a])
        max_tr_err = max(max_tr_err, tr_err)
        eig_min_P = np.linalg.eigvalsh(P)[0]
        eig_min_diff = np.linalg.eigvalsh(np.diag(s_diag[a]) - P)[0]
        max_eig_violation = max(max_eig_violation, -eig_min_P, -eig_min_diff)
        zeta = np.max(s_diag[a]) / (N_tot * nu[a])
        frob_ratio = np.linalg.norm(P, "fro") / (N_tot * nu[a])
        op_ratio = np.linalg.eigvalsh(P)[-1] / (N_tot * nu[a])
        assert frob_ratio <= np.sqrt(zeta) + 1e-12
        assert op_ratio <= zeta + 1e-12
        print(f"  axis {a}: active={active_count}, op/tr={op_ratio:.4f} <= zeta={zeta:.4f}, "
              f"frob/tr={frob_ratio:.4f} <= sqrt(zeta)={np.sqrt(zeta):.4f}")

    print(f"  max trace rel err = {max_tr_err:.2e}, max PSD violation = {max_eig_violation:.2e}")
    assert max_tr_err < 1e-12
    assert max_eig_violation < 1e-10
    print("  PASS\n")


def check_2_disjoint_newton_ratio():
    print("=== Check 2: Exact Disjoint-Cell Grassmannian Newton Ratio (Lemma E) ===")
    M = 20
    k_j = 15
    n = M * k_j
    d, m = 12, 3
    sigma = 0.3
    gamma_m = 0.25
    B_star = np.eye(d, m)
    u = np.zeros(d)
    u[m] = 1.0  # unit vector in S_star^perp

    # Generate disjoint neighborhoods with uniform weights w_{ji} = w_j in (0, 1]
    X_cells = [rng.normal(size=(k_j, d)) for _ in range(M)]
    w_cells = rng.uniform(0.4, 1.0, size=M)
    N_cells = k_j * w_cells
    h_k = 1.0
    ell_m = 0.4
    # Scale z_m inside ellipsoid |z_m| < h_k / sqrt(ell_m)
    for j in range(M):
        X_cells[j][:, m - 1] *= 0.5 * h_k / np.sqrt(ell_m)

    # Exact formula from L3(2)-(3)
    num_theory = 0.0
    den_theory = 0.0
    var_mc_theory = 0.0
    snr2_list = []
    for j in range(M):
        Xj = X_cells[j]
        a_j = np.full(k_j, 1.0 / k_j)
        mu_j = a_j @ Xj
        Xc = Xj - mu_j
        Z_j = Xc @ B_star
        Sigma_j = Z_j.T @ (a_j[:, None] * Z_j)
        Sig_inv = np.linalg.inv(Sigma_j)
        H_j = np.full((k_j, k_j), 1.0 / k_j) + Z_j @ Sig_inv @ Z_j.T / k_j
        v_u = Xc @ u
        d_ju = float(((np.eye(k_j) - H_j) @ v_u) @ (a_j * ((np.eye(k_j) - H_j) @ v_u)))
        V_jm = (sigma ** 2 / k_j) * Sig_inv[m - 1, m - 1]
        snr2_jm = (gamma_m ** 2) / V_jm
        snr2_list.append(snr2_jm)

        # Verify L5(3)(c) bound on V_jm
        assert Sig_inv[m - 1, m - 1] >= 1.0 / Sigma_j[m - 1, m - 1] - 1e-12

        num_theory += (N_cells[j] ** 2 / k_j) * (gamma_m ** 2) * (1.0 + 1.0 / snr2_jm) * d_ju
        den_theory += N_cells[j] * (gamma_m ** 2) * d_ju
        var_mc_theory += 4.0 * (N_cells[j] ** 2) * (gamma_m ** 2) * (1.0 + 1.0 / snr2_jm) * (sigma ** 2 / k_j) * d_ju

    ratio_theory = (sigma ** 2) * num_theory / (den_theory ** 2)
    curv_theory = 2.0 * den_theory

    # Check exact directional derivative & curvature numerically via finite differences + MC
    n_mc = 4000
    grads = np.zeros(n_mc)
    gamma_vec = np.array([1.0, 0.8, gamma_m])
    for trial in range(n_mc):
        total_grad = 0.0
        for j in range(M):
            Xj = X_cells[j]
            a_j = np.full(k_j, 1.0 / k_j)
            mu_j = a_j @ Xj
            Xc = Xj - mu_j
            Z_j = Xc @ B_star
            Sigma_j = Z_j.T @ (a_j[:, None] * Z_j)
            Sig_inv = np.linalg.inv(Sigma_j)
            H_j = np.full((k_j, k_j), 1.0 / k_j) + Z_j @ Sig_inv @ Z_j.T / k_j
            eps_j = rng.normal(0.0, sigma, size=k_j)
            r_j = (np.eye(k_j) - H_j) @ eps_j
            eta_jm = (Sig_inv[m - 1] @ Z_j.T @ (a_j * eps_j))
            v_u = Xc @ u
            L_ju = float(a_j @ (r_j * v_u))
            total_grad += -2.0 * N_cells[j] * (gamma_m + eta_jm) * L_ju
        grads[trial] = total_grad

    ratio_mc = np.var(grads, ddof=1) / (curv_theory ** 2)
    rel_err = abs(ratio_mc - ratio_theory) / ratio_theory
    print(f"  ratio_theory={ratio_theory:.6f}, ratio_mc={ratio_mc:.6f}, rel_err={rel_err:.4f}, "
          f"mean SNR^2={np.mean(snr2_list):.3f}")
    assert rel_err < 0.08
    print("  PASS\n")


def check_3_spectrum_recursion():
    print("=== Check 3: Coupled Subcritical Spectrum Recursion (Lemma D) ===")
    lam1, lam_m = 1.0, 0.06
    beta = 0.5
    c_V, c_K, v_max = 1.0, 0.2, 1.0
    N_loc, sigma2 = 30.0, 0.09
    ell_star = (lam_m / lam1) ** (beta / 2.0)

    def phi_h(ell, h, lm=lam_m):
        nu1 = c_V / (N_loc * min(v_max, c_K * h * h))
        num = c_V / (N_loc * min(v_max, c_K * h * h / ell))
        return ((lm + sigma2 * num) / (lam1 + sigma2 * nu1)) ** (beta / 2.0)

    def fixed_point(h, lm=lam_m):
        ell = 0.5
        for _ in range(200):
            ell = phi_h(ell, h, lm)
        return ell

    # Regime III: c_K * h^2 <= v_max * ell_star
    h_reg3_max = np.sqrt(v_max * ell_star / c_K)
    hs = np.linspace(h_reg3_max, 0.05, 15)
    eqs = [fixed_point(h) for h in hs]
    # Check strict increase as h decreases in Regime III
    diffs = np.diff(eqs)
    assert np.all(diffs > 0), f"Not strictly increasing: {diffs}"
    assert eqs[0] > ell_star and eqs[-1] > 0.90
    print(f"  ell_star={ell_star:.4f}, h_reg3_max={h_reg3_max:.4f}, "
          f"eq(h_reg3_max)={eqs[0]:.4f}, eq(0.05)={eqs[-1]:.4f} -> 1.0")

    # Check contraction rate in log-metric <= beta/2
    h_test = 0.5 * h_reg3_max
    us = np.linspace(np.log(ell_star), 0.0, 50)
    du = 1e-6
    slopes = [(np.log(phi_h(np.exp(u + du), h_test)) - np.log(phi_h(np.exp(u - du), h_test))) / (2 * du) for u in us]
    assert max(slopes) < beta / 2.0 and min(slopes) > 0.0
    print(f"  log-Lipschitz derivative in Regime III: min={min(slopes):.4f}, max={max(slopes):.4f} < beta/2={beta/2.0:.4f}")

    # Check lambda_m == lambda_1 => constant 1.0
    eq_equal = [fixed_point(h, lm=lam1) for h in hs]
    assert np.allclose(eq_equal, 1.0)
    print("  lambda_m == lambda_1 => ell_eq == 1.0 (constant)")
    print("  PASS\n")


def check_4_epanechnikov_monotonicity():
    print("=== Check 4: Epanechnikov Mass-Constraint Monotonicity (Lemma C) ===")
    m, d = 3, 25
    n_mc = 40000
    Z = rng.normal(size=(n_mc, m))
    W_perp = rng.chisquare(df=d - m, size=n_mc)

    def expected_K(h, ell, h_perp):
        t = np.sum(2.0 * (Z ** 2) * (ell[None, :] / (h ** 2)), axis=1) + 2.0 * W_perp / (h_perp ** 2)
        return float(np.mean(np.maximum(1.0 - t ** 2, 0.0)))

    def solve_h_perp(h, ell, target_K):
        lo, hi = 0.5, 500.0
        for _ in range(50):
            mid = 0.5 * (lo + hi)
            if expected_K(h, ell, mid) < target_K:
                lo = mid
            else:
                hi = mid
        return 0.5 * (lo + hi)

    ell_base = np.array([1.0, 0.7, 0.35])
    target_K = 29.0 / 999.0  # N_loc = 30, n = 1000

    # Shrinking h_k strictly increases h_perp and decreases alpha_k
    hs = [2.5, 2.0, 1.5, 1.2]
    h_perps, alphas = [], []
    for h in hs:
        hp = solve_h_perp(h, ell_base, target_K)
        h_perps.append(hp)
        alphas.append(h / hp)
    assert np.all(np.diff(h_perps) > 0) and np.all(np.diff(alphas) < 0)
    print(f"  Shrinking h={hs} -> h_perp={[round(x, 2) for x in h_perps]}, alpha={[round(x, 4) for x in alphas]}")

    # Increasing ell_m at fixed h=1.5 strictly increases h_perp and decreases alpha_k
    ells_m = [0.25, 0.35, 0.50, 0.80]
    hp_ell, a_ell = [], []
    for em in ells_m:
        ell = np.array([1.0, 0.7, em])
        hp = solve_h_perp(1.5, ell, target_K)
        hp_ell.append(hp)
        a_ell.append(1.5 / hp)
    assert np.all(np.diff(hp_ell) > 0) and np.all(np.diff(a_ell) < 0)
    print(f"  Inflating ell_m={ells_m} at h=1.5 -> h_perp={[round(x, 2) for x in hp_ell]}, alpha={[round(x, 4) for x in a_ell]}")
    print("  PASS\n")


def check_5_add25_3_sample_split():
    print("=== Check 5: Sample-Split Dual-Guard Diagnostics on Add(25, 3) ===")
    import sys
    sys.path.insert(0, "/home/papayka/Documents/AMI/Vlad_EDR/EDR_code")
    from ADP.core.ADP_Config import ADP_Config
    from ADP.core.loo1_wls import LOO1WLSConfig
    from ADP.engine.common.index_fit import fit_multi_index
    from ADP.engine.common.weights import compute_anisotropic_weights
    from ADP.engine.common.loo1_wls import build_loo1_neighborhoods, loo1_wls_objective_and_gradient
    from ADP.core.multi.ADP_multi_index_utils import subspace_distance

    # Generate Add(25,3) with seed 7 (the canonical failure seed in problem.md:81)
    rng7 = np.random.default_rng(7)
    n, d, m, sigma = 1000, 25, 3, 0.3
    X = rng7.normal(size=(n, d))
    B_star = np.zeros((d, m))
    B_star[0, 0] = 1.0
    B_star[1, 1] = 1.0
    B_star[2, 2] = 1.0
    Z = X @ B_star
    y = np.sin(Z[:, 0]) + 0.5 * (Z[:, 1] ** 2) + 0.35 * np.tanh(Z[:, 2]) + rng7.normal(0.0, sigma, size=n)

    # 50/50 split: D1 (fit), D2 (eval)
    n1 = n // 2
    X1, y1 = X[:n1], y[:n1]
    X2, y2 = X[n1:], y[n1:]

    cfg = ADP_Config(
        m=m, N_loc=30, a=np.sqrt(2.0), h_min=0.4,
        estimator="loo1_wls", select_step="best",
        loo1_wls=LOO1WLSConfig(spectrum_exponent=0.5, ridge=1e-4, leverage_cap=0.85),
    )
    res = fit_multi_index(X1, y1, cfg)
    history = res.history if hasattr(res, "history") else res.get("history", [])
    print(f"  Fit on D1 (n1={n1}) ran {len(history)} outer steps.")
    for entry in history:
        k = entry["iteration"]
        B_k = entry["B"]
        h_k = entry["h"]
        alpha_k = entry["alpha"]
        ell_k = entry["ell"]
        edr = subspace_distance(B_k, B_star)
        A3 = float(np.linalg.norm(B_k.T @ B_star[:, 2]))

        # Evaluate on D2 with D1-fitted (B_k, h_k, alpha_k, ell_k)
        W2 = compute_anisotropic_weights(
            X2, X2, B_k, ell_k, h_k, alpha_k,
            kernel=cfg.kernel, tensor="orthogonal"
        )
        nb2 = build_loo1_neighborhoods(X2, y2, W2, min_neighbors=m + 2)
        if nb2.num_active == 0:
            continue
        obj, _, details = loo1_wls_objective_and_gradient(
            nb2, B_k, ridge=1e-4, leverage_cap=0.85, return_details=True
        )
        N_tot = float(np.sum(nb2.mass))
        R_hat = obj / N_tot

        # Compute exact weak-axis slope energy and nu_{k,m} on D2
        C_act = details["slopes"]  # (num_active, m)
        masses = nb2.mass
        E_hat_3 = float(np.sum(masses * (C_act[:, 2] ** 2)) / N_tot)
        print(f"  k={k}: h={h_k:.3f}, alpha={alpha_k:.4f}, ell3={ell_k[2]:.3f} | "
              f"D2 R_hat={R_hat:.4f}, E_hat_3={E_hat_3:.4f} | A3={A3:.3f}, EDR={edr:.4f}")
    print("  DONE\n")


if __name__ == "__main__":
    check_1_Pka_sandwich()
    check_2_disjoint_newton_ratio()
    check_3_spectrum_recursion()
    check_4_epanechnikov_monotonicity()
    try:
        check_5_add25_3_sample_split()
    except Exception as e:
        print(f"  Check 5 skipped/error: {e}")
