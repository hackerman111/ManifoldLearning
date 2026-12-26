"""One fixed measurement design for an unknown oscillatory link."""

import json
import time

from run_osc import (
    CFG,
    HERE,
    clustered_points,
    fit_harmonics,
    grass,
    method_seed,
    np,
    refit,
    select_basis,
)

SPEC = json.loads((HERE / "multiscale.json").read_text())


def design_points(independent, anchor):
    """Call before measuring y. Two local clouds share one Gaussian center."""
    if independent.shape != (CFG["n"], CFG["d"]) or anchor.shape != (CFG["d"],):
        raise ValueError("This design uses 1000 rows and 25 features")
    x = independent.copy()
    start = 0
    for count, scale in SPEC["groups"][:-1]:
        x[start:] = clustered_points(x[start:], anchor, count, scale)
        start += count
    return x


def estimate(x, y, *, seed=1):
    """Return fits for path-only starts and for path plus harmonic search.

    Requires responses measured at design_points in the original block order.
    """
    x, y = np.asarray(x, float), np.asarray(y, float)
    if x.shape != (CFG["n"], CFG["d"]) or y.shape != (len(x),):
        raise ValueError("Use the rows produced by design_points")
    if not np.isfinite(x).all() or not np.isfinite(y).all() or np.var(y) == 0:
        raise ValueError("Expected finite data and nonconstant responses")
    ms = method_seed(seed)
    t0 = time.perf_counter()
    meta = {"stops": [], "local_status": [], "refit_status": [], "search_status": []}
    starts = []
    end = 0
    for count, scale in SPEC["groups"][:-1]:
        group = slice(end, end + count)
        end += count
        u, v = x[group], y[group]
        z = (u - u.mean(axis=0)) / scale
        _, pilots, _, stops = grass(z, v, ms)
        meta["stops"].extend(stops)
        pooled, _ = select_basis(z, v, pilots)
        fits = [refit(z, v, b) for b in [pooled, *pilots]]
        meta["local_status"].extend(f.status for f in fits)
        local = min(fits, key=lambda f: f.mse)
        starts.append((scale, z, v, pooled, local))

    def expand(waves):
        middle = refit(x[:end], y[:end], waves)
        final = refit(x, y, middle.waves)
        meta["refit_status"].extend([middle.status, final.status])
        return final

    paths = [expand(f.waves / s) for s, _, _, _, f in starts]
    idx = int(np.argmin([p.mse for p in paths]))
    meta["path_seconds"] = time.perf_counter() - t0
    meta["path_scale"] = starts[idx][0]
    extended = paths.copy()
    for j, (scale, z, v, pooled, local) in enumerate(starts):
        other, _, statuses = fit_harmonics(z, v, pooled, seed=CFG["harmonic_stream"])
        meta["search_status"].extend(statuses)
        if other.mse < local.mse:
            candidate = expand(other.waves / scale)
            if candidate.mse < paths[j].mse:
                extended[j] = candidate
    best = int(np.argmin([p.mse for p in extended]))
    meta["total_seconds"] = time.perf_counter() - t0
    meta["chosen_scale"] = starts[best][0]
    return paths[idx], extended[best], meta
