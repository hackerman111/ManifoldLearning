"""Paired statistics for the two evaluations of a single cloud."""

import csv
from collections import defaultdict

from audit import write
from residual import SPEC
from single import CFG, OUT, PLAN, np


def summarize(name):
    with (OUT / f"{name}.csv").open() as stream:
        groups = defaultdict(lambda: defaultdict(dict))
        for r in csv.DictReader(stream):
            group = r.get("scheme", r.get("a"))
            seed = int(r["seed"])
            arm = r["arm"]
            assert seed not in groups[group][arm]
            groups[group][arm][seed] = r
    config = PLAN if name == "single" else SPEC
    arms = {"pool", "grass", "mave"}
    if name == "residual":
        arms.add("rescue")
    assert set(groups) == (
        set(SPEC["designs"])
        if name == "residual"
        else set(map(str, PLAN["frequencies"]))
    )
    n = config["replicates"]
    seeds = [config["first_seed"] + i for i in range(n)]
    samples = np.random.default_rng(CFG["bootstrap"]["seed"]).integers(
        0, n, size=(CFG["bootstrap"]["draws"], n)
    )
    for group, series in groups.items():
        assert set(series) == arms
        assert all(sorted(v) == seeds for v in series.values())

        def values(arm, metric, series=series):
            return np.array([float(series[arm][i][metric]) for i in seeds])

        for arm in sorted(series):
            edr = values(arm, "edr")
            stats = {
                "series": name,
                "scheme": group if name == "residual" else "single",
                "a": SPEC["frequency"] if name == "residual" else group,
                "arm": arm,
                "n": n,
                "edr": edr.mean(),
                "max_edr": edr.max(),
                "edr_le_01": int((edr <= 0.1).sum()),
                "lost": int((values(arm, "worst") >= 0.9).sum()),
                "median_sec": np.median(values(arm, "seconds")),
                "max_rss_mib": values(arm, "rss_mib").max(),
            }
            if arm == "rescue":
                stats["replaced"] = int(
                    sum(values(arm, "candidate_mse") < values(arm, "pool_mse"))
                )
                stats["median_extra_sec"] = np.median(
                    values(arm, "seconds") - values("pool", "seconds")
                )
            if arm in ("pool", "rescue"):
                for ref in ("mave", "pool") if arm == "rescue" else ("mave",):
                    diff = edr - values(ref, "edr")
                    lo, hi = np.quantile(diff[samples].mean(axis=1), [0.025, 0.975])
                    stats["wins_" + ref] = int((diff < 0).sum())
                    stats["delta_" + ref] = diff.mean()
                    stats["low_" + ref] = lo
                    stats["high_" + ref] = hi
            yield stats


if __name__ == "__main__":
    write("local_summary.csv", [*summarize("single"), *summarize("residual")])
