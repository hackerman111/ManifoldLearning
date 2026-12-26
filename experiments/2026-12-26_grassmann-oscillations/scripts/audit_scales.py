"""Recreate inputs and independently score both radii on every saved seed."""

import json
from collections import Counter

from audit import check_harmonic, write
from run_scales import CFG, SPEC, data_hash, dataset, np, path

ARMS = ("grass", "pool", "path", "search", "mave")


def compare():
    rows = []
    statuses = {
        k: Counter() for k in ("stops", "local_status", "refit_status", "search_status")
    }
    radii = [s for _, s in SPEC["groups"][:-1]]
    for family in SPEC["families"]:
        for seed in range(SPEC["first_seed"], SPEC["first_seed"] + SPEC["replicates"]):
            raw = json.loads(path(family, seed).read_text())
            x, y, truth = dataset(family, seed)
            assert (raw["family"], raw["seed"]) == (family, seed)
            assert raw["sha256"] == data_hash(x, y, truth)
            meta, fits = raw["meta"], raw["fits"]
            assert set(fits) == set(ARMS)
            assert meta["chosen_scale"] in radii and meta["path_scale"] in radii
            assert meta["total_seconds"] >= meta["path_seconds"] > 0
            assert fits["search"]["mse"] <= fits["path"]["mse"]
            assert len(meta["local_status"]) == len(meta["stops"]) + len(radii)
            for k, counter in statuses.items():
                counter.update(meta[k])
            for arm in ARMS:
                item = fits[arm]
                b = np.array(item["basis"])
                np.testing.assert_allclose(
                    b.T @ b, np.eye(CFG["m"]), rtol=0, atol=1.0e-10
                )
                r = (np.eye(CFG["d"]) - b @ b.T) @ truth
                keys = ("edr", "worst", "b1", "b2", "b3")
                values = [
                    np.linalg.norm(r) / np.sqrt(CFG["m"]),
                    np.linalg.norm(r, ord=2),
                    *np.linalg.norm(r, axis=0),
                ]
                np.testing.assert_allclose(
                    [item[k] for k in keys], values, rtol=0, atol=1e-10
                )
                extra = {}
                if arm in ("path", "search"):
                    check_harmonic(x, y, item, b)
                    extra = {
                        "scale": meta[
                            "chosen_scale" if arm == "search" else "path_scale"
                        ],
                        "mse_ratio": item["mse"] / y.var(),
                        "status": item["status"],
                    }
                if arm in ("grass", "mave"):
                    extra["status"] = raw[arm + "_status"]
                rows.append(
                    dict(
                        family=family,
                        seed=seed,
                        arm=arm,
                        **dict(zip(keys, values, strict=True)),
                        seconds=item["seconds"],
                        rss_mib=raw["mave_rss_mib" if arm == "mave" else "rss_mib"],
                        **extra,
                    )
                )
    print("Local Grassmann and harmonic solver statuses", statuses)
    return rows


def summarize(rows):
    results = []
    for family in SPEC["families"]:
        group = [r for r in rows if r["family"] == family]
        for arm in ARMS:
            sub = [r for r in group if r["arm"] == arm]
            assert len({r["seed"] for r in sub}) == len(sub) == SPEC["replicates"]
            edr = np.array([r["edr"] for r in sub])
            result = {
                "family": family,
                "arm": arm,
                "n": len(sub),
                "edr": edr.mean(),
                "sd": edr.std(ddof=1),
                "max_edr": edr.max(),
                "edr_le_01": int(sum(edr <= 0.1)),
                "lost": sum(r["worst"] >= 0.9 for r in sub),
                "worst": np.mean([r["worst"] for r in sub]),
                "median_sec": np.median([r["seconds"] for r in sub]),
                "max_rss_mib": max(r["rss_mib"] for r in sub),
            }
            if arm in ("path", "search"):
                result["solver_warnings"] = sum(r["status"] != 0 for r in sub)
                result["first_scale"] = sum(
                    r["scale"] == SPEC["groups"][0][1] for r in sub
                )
            results.append(result)
    return results


if __name__ == "__main__":
    data = compare()
    summary = summarize(data)
    write("scales.csv", data)
    write("scales_summary.csv", summary)
    print("Checked", len(data), "bases")
    print(Counter((r["arm"], r.get("status")) for r in data))
    for r in data:
        if r["arm"] in ("path", "search") and r["edr"] > 0.1:
            print("EDR > 0.1", r)
