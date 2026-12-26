"""Paired zero-noise rerun and separate, truth-assisted starting point diagnostic."""

import json
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
from dataclasses import replace

from audit import check_harmonic, spectrum, write
from run_osc import (
    CFG,
    OUT,
    data_hash,
    method_seed,
    np,
    python_fits,
    reference,
    refit,
    sample,
    target,
)


def diagnose(seed):
    from design import catalog, generate

    x, y, truth = sample("independent", 8, seed)
    raw = json.loads(target(("independent", 8, seed, "python"), "test").read_text())
    assert raw["sha256"] == data_hash(x, y, truth)
    original = next(
        t for t in catalog("seven-families") if t.name == "family-oscillatory"
    )
    u, clean, b = generate(replace(original, n=len(x), d=x.shape[1], noise=0), seed)
    np.testing.assert_array_equal(x, u)
    np.testing.assert_array_equal(truth, b)
    fits = python_fits(x, clean, method_seed(seed), False)
    rows = []
    for arm, item in fits.items():
        basis = np.asarray(item["basis"])
        item["basis"] = basis.tolist()
        if arm == "harmonic":
            check_harmonic(x, clean, item, basis)
        status = item.get("final", "")
        if arm == "grass":
            status = item["stops"][item["selected"]]
        rows.append(
            dict(
                seed=seed,
                arm=arm,
                noise=0,
                status=status,
                **reference.scores(basis, truth),
            )
        )

    # Rotate all true directions towards an orthogonal frame through equal angles.
    z = np.random.default_rng([seed, 87]).normal(size=truth.shape)
    perpendicular = np.linalg.qr(z - truth @ (truth.T @ z))[0]
    for sine in (0, 0.1, 0.15, 0.2, 0.3, 0.5):
        start = np.sqrt(1 - sine**2) * truth + sine * perpendicular
        np.testing.assert_allclose(
            reference.scores(start, truth)["edr"], sine, atol=1e-12
        )
        fit = refit(x, y, spectrum(start, 8))
        check_harmonic(x, y, vars(fit), fit.basis)
        rows.append(
            dict(
                seed=seed,
                arm="oracle_start",
                noise=CFG["noise"],
                status=fit.status,
                start_edr=sine,
                **reference.scores(fit.basis, truth),
            )
        )
    path = OUT / "raw" / "diagnose" / f"{seed}.json"
    path.write_text(
        json.dumps(
            {"seed": seed, "clean_sha256": data_hash(x, clean, truth), "fits": fits},
            allow_nan=False,
        )
    )
    return rows


if __name__ == "__main__":
    (OUT / "raw" / "diagnose").mkdir(exist_ok=True, parents=True)
    seeds = range(CFG["first_seed"], CFG["first_seed"] + CFG["replicates_at_8"])
    with ProcessPoolExecutor(
        max_workers=8, mp_context=multiprocessing.get_context("spawn")
    ) as pool:
        rows = [r for result in pool.map(diagnose, seeds) for r in result]
    write("diagnose.csv", rows)
    for row in rows[:9]:
        keys = ("arm", "start_edr")
        sub = [r for r in rows if all(r.get(k) == row.get(k) for k in keys)]
        print(
            row["arm"],
            row.get("start_edr"),
            len(sub),
            np.mean([r["edr"] for r in sub]),
            sum(r["edr"] <= 0.1 for r in sub),
            sum(r["worst"] >= 0.9 for r in sub),
        )
