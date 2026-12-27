"""Audit projections, replay query geometry and compare on matched seeds."""

import csv
import json
from collections import Counter, defaultdict

from bench import CFG, OUT, active, data_hash, dataset, jobs, method_seed, np, path


def replay(info, mode, truth, response, noise, ms, dig):
    """Reconstruct queries from recorded bases without repeating the optimizer."""
    d = CFG["d"]
    rng = np.random.default_rng(ms)
    t = np.r_[0.0, np.geomspace(0.008, 1.35, 9)]
    u, v = rng.normal(size=(2, 10, 1, d))
    pilot = (u * np.cos(t)[None, :, None] + v * np.sin(t)[None, :, None]).reshape(-1, d)
    pts = [pilot]
    yy = [response(pilot) + noise[:100]]
    s = 0.14 if mode == "fixed" else active.choose_radius(t, yy[0].reshape(10, 10))
    assert s == info["radius"]
    centers = rng.normal(size=(6, 1, d)) * np.sqrt(1.0 - s**2)
    q = None
    for i, step in enumerate(info["trace"]):
        rotation, r = np.linalg.qr(rng.normal(size=(6, d, d)))
        rotation *= np.sign(np.diagonal(r, axis1=-2, axis2=-1))[:, None, :]
        frame = np.sqrt(d) * np.concatenate((rotation, -rotation), axis=1)
        np.testing.assert_allclose(
            frame.transpose(0, 2, 1) @ frame / (2 * d),
            np.tile(np.eye(d), (6, 1, 1)),
            atol=1.0e-12,
        )
        scale = (1, 2.2, 6)[i]
        matrix = np.eye(d)
        if i and mode != "isotropic":
            matrix = scale * matrix + (0.85 - scale) * (q @ q.T)
        x = (centers + s * (frame @ matrix)).reshape(-1, d)
        pts.append(x)
        yy.append(response(x) + noise[100 + i * 300 : 400 + i * 300])
        assert step["selected"] == min(step["losses"], key=step["losses"].get)
        q = np.array(step["basis"])
        for basis in (q, np.array(step["initial"])):
            np.testing.assert_allclose(
                basis.T @ basis, np.eye(CFG["m"]), rtol=0, atol=1.0e-10
            )
    assert len(pts) == 4 and sum(map(len, pts)) == info["measurements"] == CFG["n"]
    assert data_hash(np.vstack(pts), np.concatenate(yy), truth) == dig


def metrics(q, truth):
    r = (np.eye(len(q)) - q @ q.T) @ truth
    return [
        np.linalg.norm(r) / np.sqrt(CFG["m"]),
        np.linalg.norm(r, ord=2),
        *np.linalg.norm(r, axis=0),
    ]


def audit():
    rows = []
    stops = Counter()
    for job in jobs():
        family, seed, design = job
        raw = json.loads(path(job).read_text())
        assert tuple(raw["job"]) == job
        meta, fits = raw["meta"], raw["fits"]
        x, y, truth, response, eps = dataset(family, seed)
        expected = {"mave", "grass", "pool"}
        if design == "active":
            expected.update(("adaptive", "fixed", "isotropic"))
            digest = fits["adaptive"]["sha256"]
            assert meta["adaptive"]["radius"] == meta["isotropic"]["radius"]
            assert meta["adaptive"]["trace"][0] == meta["isotropic"]["trace"][0]
        else:
            expected.add("spectral")
            digest = data_hash(x, y, truth)
            bank = meta["spectral"]
            best = max(bank["scores"], key=bank["scores"].get)
            if bank["winner"] == "fallback":
                assert bank["scores"][best] < 0.05
                np.testing.assert_array_equal(
                    fits["spectral"]["basis"], fits["pool"]["basis"]
                )
            else:
                assert bank["winner"] == best and bank["scores"][best] >= 0.05
        assert set(fits) == expected
        stops[("grass", meta["grass"]["stops"][meta["grass"]["selected"]])] += 1
        stops[("mave", meta["mave_status"])] += 1
        for arm, item in fits.items():
            q = np.array(item["basis"])
            np.testing.assert_allclose(q.T @ q, np.eye(CFG["m"]), rtol=0, atol=1.0e-10)
            values = metrics(q, truth)
            keys = ("edr", "worst", "b1", "b2", "b3")
            np.testing.assert_allclose(
                [item[k] for k in keys], values, rtol=0, atol=1.0e-10
            )
            if arm not in ("isotropic", "fixed"):
                assert item["sha256"] == digest
            assert np.isfinite(item["seconds"]) and item["seconds"] > 0
            extra = {}
            if arm in ("fixed", "isotropic", "adaptive"):
                info = meta[arm]
                replay(
                    info, arm, truth, response, eps, method_seed(seed), item["sha256"]
                )
                extra["radius"] = info["radius"]
                for i, step in enumerate(info["trace"], 1):
                    stops[(arm, step["stop"])] += 1
                    extra[f"stage{i}"] = metrics(np.array(step["basis"]), truth)[0]
                    extra[f"grass{i}"] = metrics(np.array(step["initial"]), truth)[0]
                    extra[f"chosen{i}"] = step["selected"]
                    extra[f"stop{i}"] = step["stop"]
                np.testing.assert_array_equal(q, info["trace"][-1]["basis"])
            elif arm == "spectral":
                extra = {
                    "winner": bank["winner"],
                    "max_validation": max(bank["scores"].values()),
                }
            elif arm == "grass":
                extra["stop"] = meta["grass"]["stops"][meta["grass"]["selected"]]
            elif arm == "mave":
                extra["stop"] = meta["mave_status"]
            rows.append(
                {
                    "family": family,
                    "seed": seed,
                    "design": design,
                    "arm": arm,
                    **dict(zip(keys, values, strict=True)),
                    "seconds": item["seconds"],
                    "rss_mib": meta["mave_rss_mib" if arm == "mave" else "rss_mib"],
                    **extra,
                }
            )
    print("Solver status", stops)
    return rows


def summarize(rows):
    by = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        series = by[r["family"], r["design"]][r["arm"]]
        assert r["seed"] not in series
        series[r["seed"]] = r
    results = []
    pairs = []
    for (family, design), arms in by.items():
        n = CFG["replicates_original"] if family == "original8" else CFG["replicates"]
        seeds = list(range(CFG["first_seed"], CFG["first_seed"] + n))
        assert all(sorted(v) == seeds for v in arms.values())

        def values(arm, key, arms=arms, seeds=seeds):
            return np.array([arms[arm][i][key] for i in seeds])

        main = "adaptive" if design == "active" else "spectral"
        spec = CFG["bootstrap"]
        draw = np.random.default_rng(spec["seed"]).integers(0, n, (spec["draws"], n))
        for arm in sorted(arms):
            edr = values(arm, "edr")
            stats = {
                "family": family,
                "design": design,
                "arm": arm,
                "n": n,
                "edr": edr.mean(),
                "sd": edr.std(ddof=1),
                "max_edr": edr.max(),
                "median": np.median(edr),
                "ok": int(sum(edr <= 0.1)),
                "lost": int(sum(values(arm, "worst") >= 0.9)),
                "seconds": np.median(values(arm, "seconds")),
                "max_rss_mib": values(arm, "rss_mib").max(),
            }
            if arm in ("adaptive", "fixed", "isotropic"):
                stats["radius"] = np.median(values(arm, "radius"))
                for i in (1, 2, 3):
                    stats[f"stage{i}"] = values(arm, f"stage{i}").mean()
            elif arm == "spectral":
                stats["fallback"] = int(sum(values(arm, "winner") == "fallback"))
            results.append(stats)
            if arm == main:
                continue
            diff = values(main, "edr") - edr
            lo, hi = np.quantile(diff[draw].mean(1), [0.025, 0.975])
            pairs.append(
                {
                    "family": family,
                    "design": design,
                    "arm": main,
                    "ref": arm,
                    "same_inputs": arm not in ("fixed", "isotropic"),
                    "n": n,
                    "wins": int(sum(diff < 0)),
                    "ties": int(sum(diff == 0)),
                    "delta": diff.mean(),
                    "low": lo,
                    "high": hi,
                }
            )
    return results, pairs


def write(name, rows):
    with (OUT / name).open("w", newline="") as out:
        fields = list(dict.fromkeys(k for row in rows for k in row))
        writer = csv.DictWriter(out, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


if __name__ == "__main__":
    scores = audit()
    summary, paired = summarize(scores)
    write("scores.csv", scores)
    write("summary.csv", summary)
    write("paired.csv", paired)
    print("Checked", len(scores), "fits from", len(list(jobs())), "jobs")
    for row in summary:
        if row["arm"] in ("adaptive", "spectral"):
            print(
                row["family"], row["arm"], round(row["edr"], 5), row["ok"], row["lost"]
            )
