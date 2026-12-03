"""Adversarial verification script for Round 1 draft p2."""
import numpy as np
from scipy.integrate import quad


def test_1_singular_design_in_B_loc():
    """Counterexample: when d - m > 2 * N_loc, there exists Y0 in B_loc such that
    Z_j(Y0) is EXACTLY rank-deficient (sigma_min = 0), so P_j(Y) is discontinuous on B_loc
    and ||c_j^*||_2 blows up, invalidating the Lipschitz net-discretization in Lemmas C(2) & D(2).
    """
    rng = np.random.default_rng(42)
    d, m, N_loc = 100, 3, 30
    X_j = rng.standard_normal((N_loc, d))
    X_j_c = X_j - X_j.mean(axis=0, keepdims=True)
    B_star = np.eye(d, m)
    B_perp = np.eye(d)[:, m:]

    # Strong axes v_1=v_2=0.25, weak axis v_3=1.0
    v = np.array([0.25, 0.25, 1.0])
    Sigma_par = np.diag(v)

    # Solve X_j_c @ B_perp @ e_3 = - X_j_c @ b_{*,3} with minimum norm
    V_j = X_j_c @ B_perp  # (N_loc, d-m)
    rhs = -X_j_c @ B_star[:, 2]
    e_3, *_ = np.linalg.lstsq(V_j, rhs, rcond=None)
    residual = np.linalg.norm(V_j @ e_3 - rhs)

    E = np.zeros((d, m))
    E[:, 2] = B_perp @ e_3
    op_norm = np.linalg.norm(E @ np.linalg.inv(np.sqrt(Sigma_par)), ord=2)

    # Construct Y0 = (B_star + E) (I + E^T E)^{-1/2}
    M = np.eye(m) + E.T @ E
    eigvals, eigvecs = np.linalg.eigh(M)
    M_inv_sqrt = eigvecs @ np.diag(1.0 / np.sqrt(eigvals)) @ eigvecs.T
    Y0 = (B_star + E) @ M_inv_sqrt

    Z_j_Y0 = X_j_c @ Y0
    s_min = np.linalg.svd(Z_j_Y0, compute_uv=False)[-1]
    print(f"[TEST 1 - Singular Z_j(Y0) in B_loc] d={d}, m={m}, N_loc={N_loc}")
    print(f"  ||E Sigma_par^(-1/2)||_op = {op_norm:.4f} (<= 1 => Y0 in B_loc: {op_norm <= 1.0})")
    print(f"  ||V_j e_3 + X_j_c b_{{*,3}}||_2 = {residual:.2e}")
    print(f"  sigma_min(Z_j(Y0)) = {s_min:.2e} (EXACTLY SINGULAR!)")
    assert op_norm < 1.0 and s_min < 1e-12


def test_2_lemma_D1_inequality_direction():
    """Counterexample to Lemma D(1) L216: 8n/N_loc <= 8J is FALSE whenever n > J * N_loc."""
    J = 10
    N_loc = 30
    N_j = np.array([100] + [30] * (J - 1))  # all N_j >= N_loc
    n = int(N_j.sum())
    lhs_coeff = 8 * n / N_loc
    rhs_coeff = 8 * J
    print(f"\n[TEST 2 - Lemma D(1) L216 reversed inequality]")
    print(f"  J={J}, N_loc={N_loc}, n={n}: 8n/N_loc = {lhs_coeff:.2f} > 8J = {rhs_coeff:.2f}")
    assert lhs_coeff > rhs_coeff


def test_3_fisher_radial_score_L143():
    """Check L143 of Theorem 1(b): E[(w tanh w - u_b)^2] for w = u_b + sqrt(u_b) Z."""
    print("\n[TEST 3 - Theorem 1(b) L143 radial score variance]")
    for u in [0.1, 0.5, 0.8, 1.0, 2.0, 5.0]:
        def integrand(z):
            w = u + np.sqrt(u) * z
            return ((w * np.tanh(w) - u) ** 2) * np.exp(-0.5 * z**2) / np.sqrt(2 * np.pi)

        val, _ = quad(integrand, -10, 10)
        draft_intermediate = min(2 * u + 2, 10 * u**2) if u <= 1.0 else 4 * u
        draft_claimed = min(4 * u, 10 * u**2)
        tight_bound = min(u, 9 * u**2)
        print(
            f"  u={u:3.1f}: exact={val:.4f}, L143_interm={draft_intermediate:.4f}, "
            f"L143_claim={draft_claimed:.4f}, true_tight={tight_bound:.4f}"
        )
        assert val <= tight_bound + 1e-9
    # Show L143 logical gap at u = 0.5: min(2u+2, 10u^2) = 2.5 > 4u = 2.0
    u = 0.5
    assert min(2 * u + 2, 10 * u**2) > min(4 * u, 10 * u**2)
    print("  Confirmed L143 logical gap at u=0.5: min(2u+2, 10u^2)=2.5 > 4u=2.0 (though true value <= u).")


def test_4_van_trees_sign_ambiguity_L150():
    """Check L150: sin^2(theta(b_hat, b)) >= 1/4 ||b_hat - b||^2 FAILS at b_hat = -b without sign alignment."""
    b = np.array([1.0, 0.0, 0.0])
    b_hat = -b
    sin2 = 1.0 - float((b_hat @ b) ** 2)
    l2_sq = float(np.sum((b_hat - b) ** 2))
    print(f"\n[TEST 4 - Theorem 1(b) L150 sign ambiguity]")
    print(f"  At b_hat = -b: sin^2(theta) = {sin2:.1f}, (1/4)||b_hat - b||^2 = {0.25 * l2_sq:.1f}")
    assert sin2 < 0.25 * l2_sq


def test_5_lemma_C2_net_error_small_E():
    """Illustrate L209 net bug: for ||E||_F << eps_net, snapping Y to Y' in net gives negative lower bound."""
    eps_net = 1e-3
    # If Y' = B_star, T(Y') = 0, so 0.5*T(Y') - ||X(Y-Y')c*||^2 <= 0 < (n/32) * sum lambda_a ||e_a||^2
    E_norm = 1e-6
    print(f"\n[TEST 5 - Lemma C(2) L209 small-E net bug]")
    print(f"  eps_net={eps_net}, ||E||_F={E_norm}: snapping to B_star gives T(Y')=0 => lower bound <= 0,")
    print(f"  while snapping to Y' != B_star incurs error ~ n * eps_net^2 >> n * ||E||_F^2.")


if __name__ == "__main__":
    test_1_singular_design_in_B_loc()
    test_2_lemma_D1_inequality_direction()
    test_3_fisher_radial_score_L143()
    test_4_van_trees_sign_ambiguity_L150()
    test_5_lemma_C2_net_error_small_E()
    print("\nAll adversarial checks completed.")
