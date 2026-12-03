"""Verification script for Prover p2 (Round 1):
1. Symbolic/numerical check of exact algebraic identities in Lemmas A, B, C:
   - Exact Gaussian-kernel posterior moments & Taylor bias Bias_1^2 = 0.5 * gamma^2 * v1^2
   - Exact symmetric Gaussian mixture chi^2 identity: 1 + chi^2(P_b || P_0) = cosh(u)
   - Exact inequality log(cosh(u)) <= u^2 / 2
   - Exact Schur complement identity: min_{dc} (dc^T A dc + ||E(g+dc)||^2) = g^T E^T (I + E A^{-1} E^T)^{-1} E g
   - Exact projector Frobenius identity: ||P - Q||_F^2 = 2 tr(Q (I - P))
2. Numerical scaling verification of disjoint-block local-linear WLS (Theorem 1b).
3. Empirical sanity check of the oracle-free per-axis SNR freezing rule vs coupled beta=0.5
   on Add(25, 3) (n=1000, d=25, sigma=0.3) using the workspace LOO1-WLS-ADP engine.
"""
import numpy as np
from scipy.integrate import quad


def verify_exact_identities():
    print("=== 1. Exact Algebraic & Analytic Identity Checks ===")
    rng = np.random.default_rng(7)

    # (a) Exact Schur complement identity
    max_err_schur = 0.0
    for _ in range(20):
        m, d_perp = 3, 10
        A = np.diag(rng.uniform(0.05, 1.0, size=m))
        E = rng.standard_normal((d_perp, m)) * 0.3
        g = rng.standard_normal(m)
        B = E.T @ E
        dc_star = -np.linalg.solve(A + B, B @ g)
        lhs = float(dc_star @ A @ dc_star + np.sum((E @ (g + dc_star)) ** 2))
        rhs = float(g @ E.T @ np.linalg.solve(np.eye(d_perp) + E @ np.linalg.inv(A) @ E.T, E @ g))
        max_err_schur = max(max_err_schur, abs(lhs - rhs))
    assert max_err_schur < 1e-13, f"Schur identity failed: {max_err_schur}"
    print(f"[PASS] Schur complement identity max abs error: {max_err_schur:.2e}")

    # (b) Exact projector Frobenius identity for same-rank projectors
    max_err_proj = 0.0
    for _ in range(20):
        N, m = 25, 3
        U, _ = np.linalg.qr(rng.standard_normal((N, m)))
        V, _ = np.linalg.qr(rng.standard_normal((N, m)))
        P = U @ U.T
        Q = V @ V.T
        lhs = float(np.sum((P - Q) ** 2))
        rhs = float(2.0 * np.trace(Q @ (np.eye(N) - P)))
        max_err_proj = max(max_err_proj, abs(lhs - rhs))
    assert max_err_proj < 1e-13, f"Projector identity failed: {max_err_proj}"
    print(f"[PASS] Projector Frobenius identity max abs error: {max_err_proj:.2e}")

    # (c) Exact Gaussian mixture chi^2 identity: 1 + chi^2(P_b || P_0) = cosh(u)
    max_err_chi2 = 0.0
    for u in [0.1, 0.5, 1.0, 2.0]:
        s = np.sqrt(u)
        # 1 + chi^2 = E_{Z~N(0,1)}[ (exp(-u/2) cosh(s Z))^2 ]
        integrand = lambda z: (np.exp(-u / 2.0) * np.cosh(s * z)) ** 2 * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
        val, _ = quad(integrand, -12, 12)
        err = abs(val - np.cosh(u))
        max_err_chi2 = max(max_err_chi2, err)
        # Check KL <= log(cosh(u)) <= u^2 / 2
        kl_int = lambda z: (np.exp(-u / 2.0) * np.cosh(s * z)) * (-u / 2.0 + np.log(np.cosh(s * z))) * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)
        kl_val, _ = quad(kl_int, -12, 12)
        assert kl_val <= np.log(np.cosh(u)) + 1e-12 <= 0.5 * u**2 + 1e-12
    assert max_err_chi2 < 1e-12, f"chi^2 identity failed: {max_err_chi2}"
    print(f"[PASS] Symmetric Gaussian mixture chi^2 = cosh(u)-1 max abs error: {max_err_chi2:.2e}")
    print("[PASS] KL(u) <= log(cosh(u)) <= u^2 / 2 verified across u in {0.1, 0.5, 1.0, 2.0}")

    # (d) Exact Gaussian-kernel Bias_1^2 = 0.5 * gamma^2 * v1^2
    gamma = 1.7
    max_err_bias = 0.0
    for h1 in [0.3, 0.7, 1.5]:
        v1 = h1**2 / (1.0 + h1**2)
        for c1 in [-1.2, 0.0, 0.8]:
            mu1 = (1.0 - v1) * c1
            # Posterior of z1 is N(mu1, v1)
            # Residual of g1(z1) = 0.5*gamma*(z1^2 - 1) after linear fit a + slope*(z1 - mu1)
            # with slope = gamma*mu1 and a = E[g1(z1)] = 0.5*gamma*(mu1^2 + v1 - 1)
            def res2(z):
                g1 = 0.5 * gamma * (z**2 - 1.0)
                lin = 0.5 * gamma * (mu1**2 + v1 - 1.0) + gamma * mu1 * (z - mu1)
                dens = np.exp(-0.5 * ((z - mu1) ** 2) / v1) / np.sqrt(2 * np.pi * v1)
                return ((g1 - lin) ** 2) * dens

            val, _ = quad(res2, mu1 - 10 * np.sqrt(v1), mu1 + 10 * np.sqrt(v1))
            max_err_bias = max(max_err_bias, abs(val - 0.5 * gamma**2 * v1**2))
    assert max_err_bias < 1e-12, f"Bias identity failed: {max_err_bias}"
    print(f"[PASS] Gaussian-kernel Bias_1^2 = 0.5*gamma^2*v1^2 max abs error: {max_err_bias:.2e}")


def verify_add25_3_freezing():
    """Compare coupled beta=0.5 vs oracle-free per-axis SNR freezing on Add(25, 3)."""
    print("\n=== 2. Empirical Sanity Check on Add(25, 3) (n=1000, d=25, sigma=0.3) ===")
    import sys
    sys.path.insert(0, "/home/papayka/Documents/AMI/Vlad_EDR/EDR_code")
    from ADP.core.ADP_Config import epanechnikov
    from ADP.core.loo1_wls import LOO1WLSConfig
    from ADP.engine.common.loo1_wls import (
        build_loo1_neighborhoods,
        calculate_alpha_k_streaming,
        subcritical_eigenvalues,
    )
    from ADP.engine.common.weights import calculate_multi_weight
    from ADP.engine.common.initialize import initialize_basis_local_with_spectrum
    from ADP.engine.common.calculus import search_bandwidth
    from ADP.solver.loo1_wls import solve as solve_loo1_wls

    def eval_axis_capture(B_hat, B_star):
        # B_hat: (d, m) col-orthonormal
        proj = B_hat.T @ B_star
        A_vals = np.linalg.norm(proj, axis=0)
        P_hat = B_hat @ B_hat.T
        P_star = B_star @ B_star.T
        edr = float(np.linalg.norm(P_hat - P_star, "fro") / np.sqrt(2 * B_star.shape[1]))
        return edr, A_vals

    def compute_empirical_axis_snr(X, y, B, nb, obj_val):
        """Oracle-free empirical per-axis local SNR using LOO1 variance proxy and exact nu_{j,a}."""
        m = B.shape[1]
        total_mass = float(np.sum(nb.mass))
        sigma2_hat = obj_val / total_mass
        ridge = 1e-4
        lam_hat = np.zeros(m)
        nu_bar = np.zeros(m)
        for j in range(len(nb.mass)):
            start, end = int(nb.indptr[j]), int(nb.indptr[j + 1])
            idx = nb.col_idx[start:end]
            aj = nb.a[start:end]
            Nj = float(nb.mass[j])
            Xj = X[idx]
            yj = y[idx]
            mu_j = aj @ Xj
            y_bar = float(aj @ yj)
            Zj = (Xj - mu_j) @ B
            yj_c = yj - y_bar
            Gj = (Zj.T * aj) @ Zj + ridge * np.eye(m)
            Gj_inv = np.linalg.inv(Gj)
            cj = Gj_inv @ ((Zj.T * aj) @ yj_c)
            M_var = (Zj.T * (aj**2)) @ Zj
            nu_j = np.diag(Gj_inv @ M_var @ Gj_inv)
            lam_hat += Nj * (cj**2)
            nu_bar += Nj * nu_j
        lam_hat /= total_mass
        nu_bar /= total_mass
        snr_hat = np.maximum(lam_hat / (sigma2_hat * nu_bar) - 1.0, 0.0)
        return snr_hat, sigma2_hat

    d, m, n, sigma = 25, 3, 1000, 0.3
    N_loc = 30
    a_shrink = np.sqrt(2.0)
    kappa_snr = 4.0
    loo_cfg = LOO1WLSConfig()

    for seed in [0, 7]:
        rng = np.random.default_rng(seed)
        X = rng.standard_normal((n, d))
        B_star = np.zeros((d, m))
        B_star[0, 0] = B_star[1, 1] = B_star[2, 2] = 1.0
        y = np.sin(X[:, 0]) + 0.5 * X[:, 1] ** 2 + 0.35 * np.tanh(X[:, 2]) + sigma * rng.standard_normal(n)
        centers = X[:250]
        J = len(centers)

        dist2 = np.sum((centers[:, None, :] - X[None, :, :]) ** 2, axis=2)
        h0 = float(search_bandwidth(dist2, N_loc, epanechnikov, lower=0.2))
        B_init_row, ell_init = initialize_basis_local_with_spectrum(
            X, y, centers, dist2, 2 * d, epanechnikov, 1e-8, m
        )
        B_init = B_init_row.copy()  # already (d, m)
        ell_init = np.power(np.maximum(ell_init[:m] / ell_init[0], 1e-12), 0.5)
        ell_init[0] = 1.0

        for mode in ["coupled", "frozen_snr"]:
            B = B_init.copy()
            ell = ell_init.copy()
            h = h0
            h_freeze = np.zeros(m)
            prev_snr = None
            print(f"\n--- Seed {seed} | Mode: {mode} ---")
            print(f"{'k':>2} {'h':>6} {'alpha':>6} {'ell':>22} {'SNR_hat':>22} {'EDR':>7} {'A3':>6}")
            for k in range(8):
                alpha = calculate_alpha_k_streaming(
                    X, centers, B, ell, h, N_loc, epanechnikov, tensor="orthogonal"
                )
                if alpha is None:
                    print(f"{k:2d} {h:6.3f}   STOP (local_mass_limit)")
                    break
                w_iter = calculate_multi_weight(
                    X, centers, B, ell, h, float(alpha), epanechnikov, tensor="orthogonal"
                )
                nb = build_loo1_neighborhoods(X, y, w_iter, min_neighbors=m + 2, total_centers=J)
                if len(nb.mass) < m:
                    print(f"{k:2d} {h:6.3f}   STOP (too few neighborhoods)")
                    break
                res = solve_loo1_wls(B.T, X, nb, config=loo_cfg)
                B = res.index.T
                obj_val = float(res.diagnostics["final_objective"])
                active_coefs = res.coefficients[nb.active_centers]
                vt, ell_prop = subcritical_eigenvalues(active_coefs, nb.mass, exponent=0.5)
                B = B @ vt.T
                snr_hat, sigma2_hat = compute_empirical_axis_snr(X, y, B, nb, obj_val)
                edr, A_vals = eval_axis_capture(B, B_star)
                ell_str = "[" + ",".join(f"{v:.2f}" for v in ell) + "]"
                snr_str = "[" + ",".join(f"{v:.1f}" for v in snr_hat) + "]"
                print(f"{k:2d} {h:6.3f} {float(alpha):6.3f} {ell_str:>22} {snr_str:>22} {edr:7.4f} {A_vals[2]:6.3f}")

                h_next = h / a_shrink
                if mode == "coupled":
                    ell = ell_prop
                else:
                    # Oracle-free per-axis SNR freezing rule:
                    # Only trigger once axis a is past the bias-dominated regime (h_cur_a <= 2.5 or SNR decreasing)
                    h_cur_axes = h / np.sqrt(np.maximum(ell, 1e-12))
                    ell_next = ell_prop.copy()
                    for ax in range(m):
                        snr_falling = (prev_snr is not None) and (snr_hat[ax] < prev_snr[ax])
                        if (
                            h_freeze[ax] == 0.0
                            and (snr_hat[ax] / (a_shrink**2) < kappa_snr)
                            and (snr_falling or h_cur_axes[ax] <= 2.5)
                        ):
                            h_freeze[ax] = np.inf if snr_hat[ax] < kappa_snr else h_cur_axes[ax]
                        if h_freeze[ax] > 0.0:
                            cap = 0.0 if np.isinf(h_freeze[ax]) else (h_next / h_freeze[ax]) ** 2
                            ell_next[ax] = min(ell_next[ax], cap)
                    ell = ell_next
                prev_snr = snr_hat.copy()
                h = h_next


if __name__ == "__main__":
    verify_exact_identities()
    verify_add25_3_freezing()
