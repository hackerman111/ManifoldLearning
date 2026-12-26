"""Recompute errors from saved bases and produce strictly paired comparisons."""

import csv
import hashlib
import json
import time
from collections import Counter, defaultdict

from study import CFG, OUT, jobs, np, reference, refine, sample, select_basis, target

WEAK = ("additive", "weak", "mixture")


def verify_basis(basis, truth, raw):
    basis = np.asarray(basis)
    np.testing.assert_allclose(basis.T @ basis, np.eye(truth.shape[1]), atol=1e-10)
    residual = truth - basis @ (basis.T @ truth)
    axes = np.linalg.norm(residual, axis=0)
    expected = [
        np.linalg.norm(residual) / np.sqrt(len(axes)),
        np.linalg.norm(residual, ord=2),
        *axes,
    ]
    observed = [
        raw[k] for k in ("edr", "worst", "b1", "b2", "b3") if raw[k] is not None
    ]
    np.testing.assert_allclose(observed, expected, rtol=0, atol=1e-10)


def collect(group):
    rows = []
    observed = set()
    for job in jobs(group):
        _, family, seed, noise, arm = job
        r = json.loads(target(job).read_text())
        if r["status"] != "ok" or r.get("warnings"):
            raise ValueError((job, r.get("exception"), r.get("warnings")))
        if tuple(r[k] for k in ("group", "family", "seed", "noise", "arm")) != job:
            raise ValueError(job)
        x, y, truth = sample(family, seed, noise)
        digest = hashlib.sha256(x.tobytes() + y.tobytes() + truth.tobytes()).hexdigest()
        method_seed = int(np.random.SeedSequence([seed, 1]).generate_state(1)[0]) % (
            2**31 - 1
        )
        if r["sha256"] != digest or r["method_seed"] != method_seed or job in observed:
            raise ValueError(job)
        observed.add(job)
        trace = r.get("trace", [])
        selection = {}
        if trace:
            k = r["selected"]
            step = trace[k]
            if k != np.argmin([t["err"] for t in trace]):
                raise ValueError((job, "selection"))
            np.testing.assert_allclose(step["edr"], r["edr"], atol=1e-12)
            for i, t in enumerate(trace):
                ratio = 1.0
                if i and "wide" in CFG["arms"][arm]:
                    ratio = min(1.0, t["h"] / CFG["relax_below_h"])
                np.testing.assert_allclose(
                    t["alpha"], ratio * t["mass_alpha"], atol=1.0e-12
                )
            selection = {
                "iteration": k,
                "h": step["h"],
                "alpha": step["alpha"],
                "mass_alpha": step["mass_alpha"],
                "mass": step["mass"],
                "peak_mass": max(t["mass"] for t in trace),
                "n_phi": r["n_phi"],
                "selected_stop": step["stop"],
                "selected_converged": int(step["converged"]),
                "converged": sum(t["converged"] for t in trace),
                "outer": len(trace),
                "inner_stops": " ".join(t["stop"] for t in trace),
            }
        variants = [(arm, r)]
        if group in ("holdout", "repeat", "path") and arm != "mave":
            other = refine(x, y, np.asarray(r["basis"]))
            saved = np.asarray(r["secondary"]["basis"])
            np.testing.assert_allclose(
                other @ other.T, saved @ saved.T, rtol=0, atol=1e-10
            )
            variants.append((arm + "+pooled", r["secondary"]))
        if group == "path" and arm == "grass":
            pilots = np.asarray(r["pilots"])
            for pilot, source in zip(pilots, trace, strict=True):
                verify_basis(pilot, truth, source)
            for name in ("select", "select+pooled"):
                candidate, scores = select_basis(
                    x, y, pilots, correct=name.endswith("+pooled")
                )
                saved = np.asarray(r[name]["basis"])
                np.testing.assert_allclose(
                    scores, r[name]["scores"], rtol=0, atol=1.0e-10
                )
                np.testing.assert_allclose(
                    candidate @ candidate.T, saved @ saved.T, rtol=0, atol=1.0e-10
                )
                variants.append((name, r[name]))
        if group in ("noise", "full") and arm != "mave":
            before = time.perf_counter()
            other = refine(x, y, np.asarray(r["basis"]))
            variants.append(
                (
                    arm + "+pooled",
                    {
                        "basis": other,
                        "seconds": time.perf_counter() - before,
                        **reference.scores(other, truth),
                    },
                )
            )
        for label, raw in variants:
            verify_basis(raw["basis"], truth, raw)
            diagnostic = selection
            if label in ("select", "select+pooled"):
                idx = int(np.argmin(raw["scores"]))
                picked = trace[idx]
                diagnostic = {
                    **selection,
                    "iteration": idx,
                    **{
                        key: picked[key] for key in ("h", "alpha", "mass_alpha", "mass")
                    },
                    "selected_stop": picked["stop"],
                    "selected_converged": int(picked["converged"]),
                }
            extra = 0 if label == arm else raw["seconds"]
            weak = (
                raw["b3"]
                if family == "additive"
                else raw["b2"]
                if family in CFG["two"]
                else None
            )
            rows.append(
                {
                    "group": group,
                    "family": family,
                    "noise": noise,
                    "seed": seed,
                    "method_seed": method_seed,
                    "arm": label,
                    "sha256": digest,
                    **{key: raw[key] for key in ("edr", "worst", "b1", "b2", "b3")},
                    "weak": weak,
                    "seconds": r["seconds"] + extra,
                    "extra": extra,
                    "rss_mib": r["rss_kib"] / 1024,
                    "stop": r["stop"],
                    **diagnostic,
                }
            )
    print(group, len(observed), "fits checked,", len(rows), "basis scores")
    return rows


def write_csv(name, rows):
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with (OUT / name).open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows):
    groups = defaultdict(lambda: defaultdict(dict))
    for r in rows:
        labels = [r["group"]]
        names = [r["family"]]
        if r["group"] in ("holdout", "repeat", "path") and r["family"] in CFG["seven"]:
            names.append("seven")
            if r["family"] != "oscillatory":
                names.append("six")
        if r["group"] in ("holdout", "repeat"):
            labels.append("combined")
        if r["group"] in ("holdout", "repeat", "path") and r["arm"] in (
            "grass",
            "mave",
            "grass+pooled",
        ):
            labels.append("all70")
        for group in labels:
            for family in names:
                groups[group, family, r["noise"]][r["arm"]][r["seed"], r["family"]] = r
    summary = []
    paired = []
    for (group, family, noise), arms in groups.items():
        fields = {"group": group, "family": family, "noise": noise}
        keys = sorted(arms["grass"])
        bands = {
            "combined": ["holdout", "repeat"],
            "all70": ["holdout", "repeat", "path"],
        }
        count = sum(CFG["groups"][name]["count"] for name in bands.get(group, [group]))
        if len(keys) != count * {"seven": 7, "six": 6}.get(family, 1):
            raise ValueError(fields)
        metrics = ["edr", "worst"]
        if family in WEAK:
            metrics.append("weak")
        rng = np.random.default_rng(CFG["bootstrap"]["seed"])
        samples = rng.integers(0, count, (CFG["bootstrap"]["draws"], count))
        for arm, values in arms.items():
            if sorted(values) != keys:
                raise ValueError((arm, fields))

            def vector(metric, data=values, order=keys):
                return np.array([data[i][metric] for i in order])

            d = vector("edr")
            summary.append(
                {
                    **fields,
                    "arm": arm,
                    "n": len(d),
                    **{k: vector(k).mean() for k in metrics},
                    "sd": d.std(ddof=1) if len(d) > 1 else None,
                    "median": np.median(d),
                    "edr_max": d.max(),
                    "edr_le_0.1": int((d <= 0.1).sum()),
                    "lost": int((vector("weak") >= CFG["severe_sine"]).sum())
                    if family in WEAK
                    else None,
                    "worst_ge_0.9": int((vector("worst") >= CFG["severe_sine"]).sum()),
                    "median_sec": np.median(vector("seconds")),
                    "max_rss_mib": max(vector("rss_mib")),
                    **(
                        {
                            "mean_mass": vector("mass").mean(),
                            "mean_peak_mass": vector("peak_mass").mean(),
                            "selected_converged": sum(vector("selected_converged")),
                            "converged": sum(vector("converged")),
                            "outer": sum(vector("outer")),
                        }
                        if arm != "mave"
                        else {}
                    ),
                }
            )
            if arm not in (
                "candidate",
                "candidate+pooled",
                "grass+pooled",
                "select",
                "select+pooled",
            ):
                continue
            refs = ["grass", "mave"] + (
                ["candidate", "grass+pooled"] if arm == "candidate+pooled" else []
            )
            if arm == "select+pooled":
                refs += ["grass+pooled", "select"]
            for ref in refs:
                for metric in metrics:
                    diff = vector(metric) - vector(metric, arms[ref])
                    # Each row of blocks contains the same seed across all families.
                    blocks = diff.reshape(count, -1).mean(axis=1)
                    ci = np.quantile(blocks[samples].mean(axis=1), [0.025, 0.975])
                    paired.append(
                        {
                            **fields,
                            "arm": arm,
                            "ref": ref,
                            "metric": metric,
                            "pairs": len(diff),
                            "wins": int(sum(diff < 0)),
                            "delta": diff.mean(),
                            "ci_low": ci[0],
                            "ci_high": ci[1],
                        }
                    )
    return summary, paired


if __name__ == "__main__":
    all_rows = [r for name in CFG["groups"] for r in collect(name)]
    stats, pairs = summarize(all_rows)
    write_csv("raw/diagnostics.csv", all_rows)
    columns = (
        "group",
        "family",
        "seed",
        "noise",
        "arm",
        "edr",
        "worst",
        "b1",
        "b2",
        "b3",
        "weak",
        "seconds",
        "extra",
        "iteration",
        "mass",
        "selected_stop",
    )
    write_csv(
        "scores.csv",
        [
            {
                k: round(r[k], 8) if isinstance(r.get(k), float) else r.get(k)
                for k in columns
            }
            for r in all_rows
        ],
    )
    write_csv("summary.csv", stats)
    write_csv("paired.csv", pairs)
    for arm in ("grass", "candidate"):
        rows = [
            r
            for r in all_rows
            if r["group"] in ("holdout", "repeat") and r["arm"] == arm
        ]
        print(arm, Counter(r["selected_stop"] for r in rows))
        print("all steps", Counter(k for r in rows for k in r["inner_stops"].split()))
        print(
            "severe losses",
            [
                (r["family"], r["seed"])
                for r in rows
                if r["weak"] is not None and r["weak"] >= CFG["severe_sine"]
            ],
        )
    for r in pairs:
        if (
            r["group"] == "combined"
            and r["arm"] == "candidate"
            and r["ref"] == "mave"
            and r["metric"] != "worst"
        ):
            print(
                r["family"],
                r["metric"],
                *(round(r[k], 5) for k in ("delta", "ci_low", "ci_high")),
            )
