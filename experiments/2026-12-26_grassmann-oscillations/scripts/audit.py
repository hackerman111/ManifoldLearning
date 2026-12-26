"""Audit each saved fit, then compare only matched data and seeds."""

import csv
import json
from collections import Counter, defaultdict

from run_osc import CFG, OUT, data_hash, jobs, method_seed, np, sample, target

ALL = {"grass", "pool", "harmonic", "mave"}
LOCAL = {"local_grass", "local_pool", "local_harmonic", "staged"}


def spectrum(truth, a):
    return a * truth @ np.array([[1, 1, 0], [1.25, -1.25, 0], [0, 0, 1.5]])


def sine_energy(w, amp):
    left, right = w[:, :, None], w[:, None, :]

    def kernel(u):
        return np.exp(-0.5 * (u**2).sum(axis=0))

    return 0.5 * amp @ (kernel(left - right) - kernel(left + right)) @ amp


def information(basis, waves):
    """Fraction of variance of the noiseless signal available in this projection."""
    amp = np.array([0.5, 0.5, 1.0])
    projected = basis.T @ waves
    residual = waves - basis @ projected
    attenuation = np.exp(-0.5 * (residual**2).sum(axis=0))
    ratio = sine_energy(projected, amp * attenuation) / sine_energy(waves, amp)
    if not -1e-12 <= ratio <= 1 + 1e-12:
        raise ValueError(ratio)
    return float(ratio), float(max(attenuation))


def check_harmonic(x, y, item, basis):
    w = np.asarray(item["waves"])
    np.testing.assert_allclose(basis @ (basis.T @ w), w, rtol=0, atol=1e-10)
    angle = x @ w
    design = np.column_stack([np.ones(len(y)), np.sin(angle), np.cos(angle)])
    fit = design @ (np.linalg.pinv(design) @ y)
    np.testing.assert_allclose(item["mse"], np.mean((y - fit) ** 2), rtol=0, atol=1e-10)


def compare(split="test"):
    rows = []
    for scheme, a, seed, method in jobs(split):
        job = scheme, a, seed, method
        raw = json.loads(target(job, split).read_text())
        if (
            raw["status"] != "ok"
            or tuple(raw[k] for k in ("scheme", "freq", "seed", "method")) != job
        ):
            raise ValueError(job)
        x, y, truth = sample(scheme, a, seed)
        assert raw["sha256"] == data_hash(x, y, truth) and raw[
            "method_seed"
        ] == method_seed(seed)
        expected = (
            {"mave"}
            if method == "mave"
            else (ALL - {"mave"}) | (LOCAL if scheme == "clustered" else set())
        )
        assert set(raw["fits"]) == expected
        waves = spectrum(truth, a)
        for arm, item in raw["fits"].items():
            b = np.array(item["basis"])
            np.testing.assert_allclose(b.T @ b, np.eye(CFG["m"]), rtol=0, atol=1e-10)
            r = truth - b @ (b.T @ truth)
            values = [
                np.linalg.norm(r) / np.sqrt(CFG["m"]),
                np.linalg.norm(r, ord=2),
                *np.linalg.norm(r, axis=0),
            ]
            keys = ("edr", "worst", "b1", "b2", "b3")
            np.testing.assert_allclose(
                [item[k] for k in keys], values, rtol=0, atol=1e-10
            )
            fraction, _ = information(b, waves)
            extra = {}
            if arm.endswith("grass"):
                pilots = np.array(item["pilots"])
                np.testing.assert_allclose(
                    pilots[item["selected"]], b, rtol=0, atol=1e-10
                )
                lower = min(
                    np.linalg.norm(truth - q @ (q.T @ truth)) / np.sqrt(CFG["m"])
                    for q in pilots
                )
                extra = {
                    "best_pilot_edr": lower,
                    "max_pilot_atten": max(information(q, waves)[1] for q in pilots),
                    "stop": item["stops"][item["selected"]],
                }
            if arm.endswith("pool"):
                assert item["selected"] == np.argmin(item["scores"])
            if "waves" in item:
                u, v = x, y
                if arm.startswith("local_"):
                    n = CFG["pilot_size"]
                    u, v = (x[:n] - x[:n].mean(axis=0)) / CFG["pilot_scale"], y[:n]
                check_harmonic(u, v, item, b)
                extra = {
                    "mse_ratio": item["mse"] / v.var(),
                    "winner": item.get("which", "refit"),
                    "final_status": item["final"],
                    "attempt_statuses": " ".join(
                        map(str, item.get("statuses", [item["final"]]))
                    ),
                }
            rows.append(
                {
                    "scheme": scheme,
                    "a": a,
                    "seed": seed,
                    "arm": arm,
                    **dict(zip(keys, values, strict=True)),
                    "available": fraction,
                    "seconds": item["seconds"],
                    "rss_mib": item["rss_kib"] / 1024,
                    **extra,
                }
            )
    return rows


def summarize(rows):
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        series = by[r["scheme"], r["a"]][r["arm"]]
        assert r["seed"] not in series
        series[r["seed"]] = r
    results = []
    pairs = []
    for (scheme, a), arms in sorted(by.items()):
        size = CFG["replicates_at_8"] if a == 8 else CFG["replicates"]
        seeds = list(range(CFG["first_seed"], CFG["first_seed"] + size))
        assert set(arms) == (ALL | LOCAL if scheme == "clustered" else ALL)
        for series in arms.values():
            assert sorted(series) == seeds

        def v(arm, key, arms=arms, seeds=seeds):
            return np.array([arms[arm][i][key] for i in seeds])

        for arm in sorted(arms):
            edr = v(arm, "edr")
            stats = {
                "scheme": scheme,
                "a": a,
                "arm": arm,
                "n": size,
                **{
                    k: v(arm, k).mean()
                    for k in ("edr", "worst", "b1", "b2", "b3", "available")
                },
                "sd": edr.std(ddof=1),
                "max_edr": edr.max(),
                "edr_le_01": int((edr <= 0.1).sum()),
                "lost": int((v(arm, "worst") >= 0.9).sum()),
                "median_sec": np.median(v(arm, "seconds")),
                "max_rss_mib": v(arm, "rss_mib").max(),
            }
            if "final_status" in arms[arm][seeds[0]]:
                stats["solver_warnings"] = int((v(arm, "final_status") != 0).sum())
            results.append(stats)
        rng = np.random.default_rng(CFG["bootstrap"]["seed"])
        samples = rng.integers(0, size, size=(CFG["bootstrap"]["draws"], size))
        main = "staged" if scheme == "clustered" else "harmonic"
        for ref in sorted(set(arms) - {main}):
            diff = v(main, "edr") - v(ref, "edr")
            lo, hi = np.quantile(diff[samples].mean(1), [0.025, 0.975])
            pairs.append(
                {
                    "scheme": scheme,
                    "a": a,
                    "arm": main,
                    "ref": ref,
                    "pairs": size,
                    "wins": int(sum(diff < 0)),
                    "delta": diff.mean(),
                    "ci_low": lo,
                    "ci_high": hi,
                }
            )
    return results, pairs


def write(name, rows):
    columns = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    data = compare()
    summary, paired = summarize(data)
    for name, rows in [
        ("scores.csv", data),
        ("summary.csv", summary),
        ("paired.csv", paired),
    ]:
        write(name, rows)
    print("checked", len(data), "basis scores in", len(list(jobs("test"))), "jobs")
    print("Grassmann", Counter(r["stop"] for r in data if "stop" in r))
    print("Harmonic", Counter(r["final_status"] for r in data if "final_status" in r))
    print(
        "All L-BFGS-B",
        Counter(i for r in data for i in r.get("attempt_statuses", "").split()),
    )
    for r in summary:
        if r["a"] == 8 or r["arm"] in ("harmonic", "staged"):
            print(
                r["scheme"],
                r["a"],
                r["arm"],
                *(
                    round(float(r[k]), 5)
                    for k in (
                        "edr",
                        "worst",
                        "edr_le_01",
                        "lost",
                        "available",
                        "median_sec",
                    )
                ),
            )
