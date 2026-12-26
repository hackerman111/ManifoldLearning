"""One-call interface for the three-index experiment, independent of the simulator."""

from run_osc import (
    CFG,
    fit_harmonics,
    grass,
    method_seed,
    np,
    refit,
    select_basis,
)


def recover(x, y, *, seed=1, clustered=False):
    """Fit the specified three-index protocol. Return a Fit and training MSE / Var(y).

    clustered=True requires y already measured at the two-scale design points,
    with the 400 local observations first. No point transformation is applied
    to previously sampled independent data.
    """
    x, y = np.asarray(x, dtype=float), np.asarray(y, dtype=float)
    if x.shape != (CFG["n"], CFG["d"]) or y.shape != (len(x),):
        raise ValueError("The benchmark expects X (1000,25), y (1000,)")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.var(y) == 0:
        raise ValueError("Expected finite data and nonconstant responses")
    n = CFG["pilot_size"] if clustered else len(y)
    scale = CFG["pilot_scale"] if clustered else 1.0
    z = (x[:n] - x[:n].mean(axis=0)) / scale if clustered else x
    _, bases, _, _ = grass(z, y[:n], method_seed(seed))
    b, _ = select_basis(z, y[:n], bases)
    fit, _, _ = fit_harmonics(z, y[:n], b, seed=CFG["harmonic_stream"])
    if clustered:
        fit = refit(x, y, fit.waves / scale)
    return fit, float(fit.mse / np.var(y))
