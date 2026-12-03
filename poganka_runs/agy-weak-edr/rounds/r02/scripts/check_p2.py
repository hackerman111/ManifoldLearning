"""Verification script for Round 2 Prover p2 (Question 2).

Checks all algebraic identities, exact constants, inequalities, and edge cases
(including rank-deficient Z_j(Y), overlapping non-uniform cells, leverage cap,
and antipodal sign-alignment) used in draft_p2.md.
"""

import numpy as np
from scipy import integrate


def check_fisher_and_van_trees():
    print("=== 1. Theorem 1 / Lemma A: Fisher Info & Sign-Aligned Chart ===")
    # 1a. Check E[w tanh w] = u_b, (1/u_b) E[(w tanh w - u_b)^2] <= min(1, 4 u_b),
    # and E[tanh^2 w] <= min(1, 2 u_b) across u_b in [1e-4, 100].
    u_grid = np.concatenate([
        np.geomspace(1e-4, 0.5, 25),
        np.linspace(0.5, 5.0, 20),
        np.geomspace(5.0, 100.0, 10),
    ])
    max_mean_err = 0.0
    max_var_ratio = 0.0
    max_tanh_ratio = 0.0
    for u in u_grid:
        s = np.sqrt(u)
        # Integrate over z in [-12, 12]
        def f_mean(z):
            w = u + s * z
            return w * np.tanh(w) * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        def f_var(z):
            w = u + s * z
            return (w * np.tanh(w) - u) ** 2 * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
        def f_t2(z):
            w = u + s * z
            return (np.tanh(w) ** 2) * np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)

        m_val, _ = integrate.quad(f_mean, -12, 12, epsabs=1e-12, epsrel=1e-12)
        v_val, _ = integrate.quad(f_var, -12, 12, epsabs=1e-12, epsrel=1e-12)
        t2_val, _ = integrate.quad(f_t2, -12, 12, epsabs=1e-12, epsrel=1e-12)

        max_mean_err = max(max_mean_err, abs(m_val - u))
        bound_var = min(1.0, 4.0 * u)
        max_var_ratio = max(max_var_ratio, (v_val / u) / bound_var)
        bound_t2 = min(1.0, 2.0 * u)
        max_tanh_ratio = max(max_tanh_ratio, t2_val / bound_t2)

    assert max_mean_err < 1e-10, f"E[w tanh w] != u_b: err={max_mean_err}"
    assert max_var_ratio <= 1.0 + 1e-9, f"Var bound violated: ratio={max_var_ratio}"
    assert max_tanh_ratio <= 1.0 + 1e-9, f"tanh^2 bound violated: ratio={max_tanh_ratio}"
    print(f"  [PASS] E[w tanh w] = u_b (max err {max_mean_err:.2e})")
    print(f"  [PASS] (1/u_b)E[(w tanh w - u_b)^2] <= min(1, 4 u_b) (max ratio {max_var_ratio:.4f})")
    print(f"  [PASS] E[tanh^2 w] <= min(1, 2 u_b) (max ratio {max_tanh_ratio:.4f})")

    # 1b. Sign-aligned chart: sin^2 theta(b_hat, Phi(theta)) >= (1/3) ||theta_hat - theta||^2
    # for all ||theta|| <= 1/2 and all b_hat in S^{p-1}
    rng = np.random.default_rng(42)
    min_ratio = np.inf
    for p in [2, 3, 5, 20]:
        q = p - 1
        # Random tests
        for _ in range(5000):
            th = rng.normal(size=q)
            th = th / np.linalg.norm(th) * (0.5 * rng.uniform(0, 1))
            b = np.concatenate([[np.sqrt(1.0 - np.dot(th, th))], th])
            b_hat = rng.normal(size=p)
            b_hat /= np.linalg.norm(b_hat)
            sgn = 1.0 if b_hat[0] >= 0 else -1.0
            b_tilde = sgn * b_hat
            th_hat = b_tilde[1:]
            sin2 = 1.0 - np.dot(b_hat, b) ** 2
            d2 = np.sum((th_hat - th) ** 2)
            if d2 > 1e-12:
                min_ratio = min(min_ratio, sin2 / d2)
        # Adversarial test: ||theta|| = 1/2, b_hat_1 = 0, th_hat = -theta / ||theta||
        th = np.zeros(q)
        th[0] = 0.5
        b = np.concatenate([[np.sqrt(0.75)], th])
        b_hat = np.zeros(p)
        b_hat[1] = -1.0
        sin2 = 1.0 - np.dot(b_hat, b) ** 2
        d2 = np.sum((b_hat[1:] - th) ** 2)
        min_ratio = min(min_ratio, sin2 / d2)

    assert min_ratio >= 1.0 / 3.0 - 1e-12, f"Chart inequality violated: min_ratio={min_ratio}"
    print(f"  [PASS] sin^2 theta >= (1/3)||theta_hat - theta||^2 (min ratio {min_ratio:.6f} == 1/3)")

    # 1c. Cosine-squared prior normalization and Fisher information
    a = 0.25
    norm_val, _ = integrate.quad(lambda t: (1.0 / a) * np.cos(np.pi * t / (2 * a)) ** 2, -a, a)
    fi_val, _ = integrate.quad(lambda t: (np.pi ** 2 / a ** 3) * np.sin(np.pi * t / (2 * a)) ** 2, -a, a)
    assert abs(norm_val - 1.0) < 1e-12
    assert abs(fi_val - (np.pi / a) ** 2) < 1e-10
    print(f"  [PASS] Cosine-squared prior norm={norm_val:.12f}, I(lambda_a)/(pi/a)^2={fi_val/(np.pi/a)**2:.12f}")


def check_snr_and_trace_identities():
    print("\n=== 2. Algorithm 1 & Theorem 2: O(k_j m^2) Trace & Q_{k,a} PSD Sandwich ===")
    rng = np.random.default_rng(123)
    n, d, m = 120, 15, 3
    X = rng.normal(size=(n, d))
    B = np.linalg.qr(rng.normal(size=(d, m)))[0]
    J = 35
    tau = 1e-3
    ell_max = 0.85

    # Build overlapping non-uniform weights
    W_mat = np.zeros((J, n))
    for j in range(J):
        dists = np.sum((X - X[j]) ** 2, axis=1)
        h2 = np.quantile(dists, 0.25)
        w = np.maximum(1.0 - (dists / h2) ** 2, 0.0)
        W_mat[j] = w

    N_j = W_mat.sum(axis=1)
    N_tot = N_j.sum()
    w_dot = W_mat.sum(axis=0)
    mu_max = np.max(w_dot) / N_tot

    M_explicit = np.zeros((n, n))
    tr_fast = 0.0
    Q_a_list = [np.zeros((n, n)) for _ in range(m)]
    nu_bar = np.zeros(m)
    g_max = np.zeros(m)

    for j in range(J):
        idx = np.where(W_mat[j] > 0)[0]
        a_j = W_mat[j, idx] / N_j[j]
        mu_j = a_j @ X[idx]
        Z_j = (X[idx] - mu_j) @ B
        G_j = Z_j.T @ (a_j[:, None] * Z_j) + tau * np.eye(m)
        G_inv = np.linalg.inv(G_j)

        # Explicit hat matrix
        H_j = np.outer(np.ones(len(idx)), a_j) + Z_j @ G_inv @ (Z_j.T * a_j[None, :])
        ell = np.diag(H_j)
        ell_tilde = np.minimum(ell, ell_max)
        D_j = np.diag(a_j / (1.0 - ell_tilde))
        I_H = np.eye(len(idx)) - H_j
        M_j = N_j[j] * (I_H.T @ D_j @ I_H)
        M_explicit[np.ix_(idx, idx)] += M_j

        # Fast O(k_j m^2) trace formula
        s0 = np.sum(a_j ** 2)
        s1 = (a_j ** 2) @ Z_j
        S2 = Z_j.T @ ((a_j ** 2)[:, None] * Z_j)
        G_S2_G = G_inv @ S2 @ G_inv
        row_sq = s0 + 2.0 * (Z_j @ (G_inv @ s1)) + np.sum((Z_j @ G_S2_G) * Z_j, axis=1)
        tr_fast += N_j[j] * np.sum((a_j / (1.0 - ell_tilde)) * (1.0 - 2.0 * ell + row_sq))

        # Slope noise operator Q_{k,a}
        for a in range(m):
            v_ja = G_inv[:, a]
            g_max[a] = max(g_max[a], G_inv[a, a])
            nu_ja = G_S2_G[a, a]
            nu_bar[a] += (N_j[j] / N_tot) * nu_ja
            vec = np.zeros(n)
            vec[idx] = a_j * (Z_j @ v_ja)
            Q_a_list[a] += (N_j[j] / N_tot) * np.outer(vec, vec)

    tr_err = abs(np.trace(M_explicit) - tr_fast)
    assert tr_err < 1e-11, f"Trace formula mismatch: {tr_err}"
    print(f"  [PASS] O(k_j m^2) tr(M_k) matches explicit trace (err {tr_err:.2e})")

    # Check Q_{k,a} PSD sandwich, trace, and Frobenius bound
    for a in range(m):
        Qa = Q_a_list[a]
        assert abs(np.trace(Qa) - nu_bar[a]) < 1e-12
        B_upper = (g_max[a] / N_tot) * np.diag(w_dot)
        min_eig = np.min(np.linalg.eigvalsh(B_upper - Qa))
        assert min_eig >= -1e-12, f"PSD sandwich failed for axis {a}: min_eig={min_eig}"
        op_Qa = np.linalg.norm(Qa, 2)
        frob_Qa = np.linalg.norm(Qa, "fro")
        assert op_Qa <= mu_max * g_max[a] + 1e-12
        assert frob_Qa ** 2 <= op_Qa * nu_bar[a] + 1e-12
        assert frob_Qa ** 2 <= mu_max * g_max[a] * nu_bar[a] + 1e-12
    print("  [PASS] Q_{k,a} PSD sandwich, ||Q_{k,a}||_op, and ||Q_{k,a}||_F^2 <= mu_max g_max nu_bar verified")


def check_loo1_lipschitz_and_overlap():
    print("\n=== 3. Lemma C & Theorem 3: Ridge LOO1-WLS Identities, Singularity, Overlap ===")
    rng = np.random.default_rng(7)
    # Deliberately choose d - m > 2 * N_loc so Z_j(Y) can be EXACTLY rank-deficient!
    n, d, m = 80, 40, 3
    X = rng.normal(size=(n, d))
    B_star = np.linalg.qr(rng.normal(size=(d, m)))[0]
    B_perp = np.linalg.qr(np.eye(d) - B_star @ B_star.T)[0][:, : d - m]
    # Ensure B_perp is exact orthogonal complement
    U_full, _, _ = np.linalg.svd(B_star, full_matrices=True)
    B_perp = U_full[:, m:]

    tau = 1e-3
    ell_max = 0.85

    # Create a single cell with k_j = 10 < d - m = 37, and construct Y0 so Z_j(Y0) is rank-deficient
    idx = np.arange(10)
    w_raw = rng.uniform(0.2, 1.0, size=10)
    N_j = np.sum(w_raw)
    a_j = w_raw / N_j
    mu_j = a_j @ X[idx]
    Xc = X[idx] - mu_j
    W_half = np.diag(np.sqrt(a_j))
    Sigma_j = Xc.T @ (a_j[:, None] * Xc)

    # Construct E with B_star^T E = 0 such that Xc (B_star + E) has column 0 = 0!
    # Solve (Xc B_perp) u = -Xc b_{star, 0} (underdetermined since 10 < 37)
    u0, _, _, _ = np.linalg.lstsq(Xc @ B_perp, -Xc @ B_star[:, 0], rcond=None)
    E_sing = np.zeros((d, m))
    E_sing[:, 0] = B_perp @ u0
    # Verify Xc (B_star + E_sing)[:, 0] == 0
    assert np.linalg.norm(Xc @ (B_star + E_sing)[:, 0]) < 1e-12
    Y_sing = (B_star + E_sing) @ np.linalg.inv(
        np.linalg.cholesky(np.eye(m) + E_sing.T @ E_sing)
    )
    # Better: exact polar factor (B_star + E)(I + E^T E)^{-1/2}
    vals, vecs = np.linalg.eigh(np.eye(m) + E_sing.T @ E_sing)
    Y_sing = (B_star + E_sing) @ (vecs @ np.diag(vals ** -0.5) @ vecs.T)
    assert np.min(np.linalg.svd(Xc @ Y_sing, compute_uv=False)) < 1e-12

    # Check 2-term identity for P_{Z,j}(Y) - P_{Z,j}(Y') at singular Y_sing
    A1 = W_half @ Xc @ Y_sing
    A2 = W_half @ Xc @ B_star
    G1 = A1.T @ A1 + tau * np.eye(m)
    G2 = A2.T @ A2 + tau * np.eye(m)
    P1 = A1 @ np.linalg.inv(G1) @ A1.T
    P2 = A2 @ np.linalg.inv(G2) @ A2.T
    rhs = (
        (np.eye(len(idx)) - P2) @ (A1 - A2) @ np.linalg.inv(G1) @ A1.T
        + A2 @ np.linalg.inv(G2) @ (A1 - A2).T @ (np.eye(len(idx)) - P1)
    )
    id_err = np.linalg.norm(P1 - P2 - rhs, "fro")
    assert id_err < 1e-12, f"2-term identity failed: {id_err}"
    print(f"  [PASS] Exact 2-term P_Z difference identity holds at rank-deficient Z_j(Y) (err {id_err:.2e})")

    # Check ridge Frobenius bound ||P1 - P2||_F^2 <= 8 sum (1/v_a) ||W^{1/2} Xc (I - P_Y) b_a||^2 + 10 tau sum (1/v_a)
    Sigma_par_diag = np.linalg.eigvalsh(A2.T @ A2)
    v_min = 0.5 * Sigma_par_diag[0]  # so Sigma_j(B_star) >= (1/2) v_min I
    P_Y = Y_sing @ Y_sing.T
    lhs_frob2 = np.linalg.norm(P1 - P2, "fro") ** 2
    rhs_bound = sum(
        8.0 / v_min * np.linalg.norm(W_half @ Xc @ ((np.eye(d) - P_Y) @ B_star[:, a])) ** 2
        + 10.0 * tau / v_min
        for a in range(m)
    )
    assert lhs_frob2 <= rhs_bound + 1e-12, f"Ridge Frob bound failed: {lhs_frob2} > {rhs_bound}"
    print(f"  [PASS] Ridge ||P_Z(Y) - P_Z(B_*)||_F^2 bound holds at singular Z_j(Y) ({lhs_frob2:.4f} <= {rhs_bound:.4f})")

    # Check Delta_j bound with leverage cap
    P0 = np.outer(np.sqrt(a_j), np.sqrt(a_j))
    B1 = np.eye(len(idx)) - P0 - P1
    B2 = np.eye(len(idx)) - P0 - P2
    ell1 = np.minimum(np.diag(P0 + P1), ell_max)
    ell2 = np.minimum(np.diag(P0 + P2), ell_max)
    Dt1 = np.diag(1.0 / (1.0 - ell1))
    Dt2 = np.diag(1.0 / (1.0 - ell2))
    Delta_j = B2 @ Dt2 @ B2 - B1 @ Dt1 @ B1
    lhs_delta = np.linalg.norm(Delta_j, "fro")
    rhs_delta = (3.0 / (1.0 - ell_max) ** 2) * np.linalg.norm(P1 - P2, "fro")
    assert lhs_delta <= rhs_delta + 1e-12
    print(f"  [PASS] ||Delta_j||_F <= 3/(1-l_max)^2 ||P_Z(Y)-P_Z(B_*)||_F ({lhs_delta:.4f} <= {rhs_delta:.4f})")

    # Check ||Y(E) - Y(E')||_F <= 2 ||E - E'||_F on B_loc (||E||_op <= 1)
    max_lip = 0.0
    for _ in range(500):
        E1 = B_perp @ rng.normal(size=(d - m, m))
        E1 = E1 / (np.linalg.norm(E1, 2) + 1e-9) * rng.uniform(0, 1)
        E2 = B_perp @ rng.normal(size=(d - m, m))
        E2 = E2 / (np.linalg.norm(E2, 2) + 1e-9) * rng.uniform(0, 1)
        v1, u1 = np.linalg.eigh(np.eye(m) + E1.T @ E1)
        Y1 = (B_star + E1) @ (u1 @ np.diag(v1 ** -0.5) @ u1.T)
        v2, u2 = np.linalg.eigh(np.eye(m) + E2.T @ E2)
        Y2 = (B_star + E2) @ (u2 @ np.diag(v2 ** -0.5) @ u2.T)
        diff_E = np.linalg.norm(E1 - E2, "fro")
        if diff_E > 1e-12:
            max_lip = max(max_lip, np.linalg.norm(Y1 - Y2, "fro") / diff_E)
    assert max_lip <= 2.0 + 1e-12
    print(f"  [PASS] Polar chart Lipschitz ||Y(E)-Y(E')||_F <= 2||E-E'||_F (max ratio {max_lip:.4f})")

    # Check overlap Frobenius bound ||M(B_*) - M(Y)||_F^2 <= O_max sum ||Delta_j||_F^2
    # and C(Y) = f^T M(Y) eps
    J = 25
    W_mat = np.zeros((J, n))
    for j in range(J):
        dists = np.sum((X - X[j]) ** 2, axis=1)
        h2 = np.quantile(dists, 0.2)
        W_mat[j] = np.maximum(1.0 - (dists / h2) ** 2, 0.0)
    supports = [set(np.where(W_mat[j] > 0)[0]) for j in range(J)]
    O_max = max(sum(1 for jp in range(J) if supports[j] & supports[jp]) for j in range(J))

    E_test = B_perp @ rng.normal(size=(d - m, m))
    E_test = E_test / np.linalg.norm(E_test, 2) * 0.4
    vt, ut = np.linalg.eigh(np.eye(m) + E_test.T @ E_test)
    Y_test = (B_star + E_test) @ (ut @ np.diag(vt ** -0.5) @ ut.T)

    M_star = np.zeros((n, n))
    M_test = np.zeros((n, n))
    sum_delta_frob2 = 0.0
    f_vec = np.sin(X @ B_star[:, 0]) + 0.5 * (X @ B_star[:, 1]) ** 2 + 0.35 * np.tanh(X @ B_star[:, 2])
    eps_vec = 0.3 * rng.normal(size=n)
    C_direct = 0.0

    for j in range(J):
        idx = np.where(W_mat[j] > 0)[0]
        Nj = W_mat[j, idx].sum()
        aj = W_mat[j, idx] / Nj
        muj = aj @ X[idx]
        Xcj = X[idx] - muj
        Wh = np.diag(np.sqrt(aj))
        P0j = np.outer(np.sqrt(aj), np.sqrt(aj))

        def build_K(Y):
            A = Wh @ Xcj @ Y
            G = A.T @ A + tau * np.eye(m)
            PZ = A @ np.linalg.inv(G) @ A.T
            Bj = np.eye(len(idx)) - P0j - PZ
            ell = np.minimum(np.diag(P0j + PZ), ell_max)
            Dt = np.diag(1.0 / (1.0 - ell))
            return Bj @ Dt @ Bj, np.eye(len(idx)) - (np.outer(np.ones(len(idx)), aj) + (Xcj @ Y) @ np.linalg.inv(G) @ ((Xcj @ Y).T * aj[None, :])), np.diag(aj / (1.0 - ell))

        Ks, _, _ = build_K(B_star)
        Kt, I_Ht, Dt_full = build_K(Y_test)
        M_star[np.ix_(idx, idx)] += Nj * (Wh @ Ks @ Wh)
        M_test[np.ix_(idx, idx)] += Nj * (Wh @ Kt @ Wh)
        sum_delta_frob2 += np.linalg.norm(Ks - Kt, "fro") ** 2
        C_direct += Nj * ((I_Ht @ f_vec[idx]) @ (Dt_full @ (I_Ht @ eps_vec[idx])))

    ov_lhs = np.linalg.norm(M_star - M_test, "fro") ** 2
    ov_rhs = O_max * sum_delta_frob2
    assert ov_lhs <= ov_rhs + 1e-10
    C_err = abs(C_direct - f_vec @ (M_test @ eps_vec))
    assert C_err < 1e-11
    print(f"  [PASS] Overlap bound ||M(B_*)-M(Y)||_F^2 <= O_max sum ||Delta_j||_F^2 ({ov_lhs:.4f} <= {ov_rhs:.4f}, O_max={O_max})")
    print(f"  [PASS] Exact cross-term identity C(Y) = f^T M(Y) eps (err {C_err:.2e})")


if __name__ == "__main__":
    check_fisher_and_van_trees()
    check_snr_and_trace_identities()
    check_loo1_lipschitz_and_overlap()
    print("\nALL CHECKS PASSED.")
