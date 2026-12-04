"""
Experiment 2A, stage 2: clip the LOWER bound of the baseline's 80% range at the opening bid. Nothing else changes.

    python experiments/experiment2a_stage2.py

new_lower = min(max(lower, opening bid), upper)
The point prediction, the upper bound, the model and the evaluation protocol are untouched; the locked holdout is never loaded.
Original and clipped ranges are compared on the same fixed development splits (ordinary and strict).

Assumption being tested, not assumed: the final price is never below the opening bid. It holds in every auction of the
development set (checked below for every training and test part of every fold). It is not validated for other data;
if it fails in new data the clipped lower bound would sit above some real prices and coverage would drop.
"""
import numpy as np
import pandas as pd
from scipy.stats import t as student_t

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the project folder holds price_advisor.py and evaluation_protocol.py

import evaluation_protocol as ep
import experiment2a_diagnostic as diag
import price_advisor as pa

HERE = Path(__file__).resolve().parent


def clip_lower(lo, hi, ob):
    return np.minimum(np.maximum(lo, ob), hi)


def check_floor(dev, grouped):
    """Price >= opening bid in the training and test part of every fold of every repeat."""
    ok, folds, slack = True, 0, np.inf
    for _, tr, te in pa._cv_splits(dev, ep.DEV_REPEATS, ep.DEV_SEED, grouped):
        for part in (tr, te):
            d = dev.price.values[part] - dev.openbid.values[part]
            ok &= bool((d >= -1e-9).all())
            slack = min(slack, d.min())
        folds += 1
    return {"folds_checked": folds, "floor_holds_in_every_fold": ok, "smallest_price_minus_openbid": round(float(slack), 4)}


def describe(y, ob, P, lo, hi, new_lo, mask):
    """Metrics for the original and the clipped range on one group; arrays have shape (repeats, auctions)."""
    rows = []
    for version, l in (("original", lo), ("clipped", new_lo)):
        w = (hi - l)[:, mask]
        covered = (y[mask] >= l[:, mask]) & (y[mask] <= hi[:, mask])
        rel = w / P[:, mask]
        row = {"version": version, "coverage_pct": 100 * covered.mean(), "width_mean_usd": w.mean(),
               "width_median_usd": np.median(w, axis=1).mean(), "width_mean_pct_of_point": 100 * rel.mean(),
               "width_median_pct_of_point": 100 * np.median(rel, axis=1).mean(),
               "coverage_pct_sd_over_repeats": 100 * covered.mean(axis=1).std(ddof=1),
               "width_mean_usd_sd_over_repeats": w.mean(axis=1).std(ddof=1)}
        if version == "clipped":
            adj = (new_lo - lo)[:, mask]
            changed = adj > 1e-12
            row.update({"lower_changed_pct": 100 * changed.mean(), "adjust_mean_usd_all": adj.mean(),
                        "adjust_mean_usd_when_changed": adj[changed].mean() if changed.any() else 0.0,
                        "adjust_median_usd_when_changed": np.median(adj[changed]) if changed.any() else 0.0,
                        "adjust_mean_pct_of_original_width": 100 * (adj / (hi - lo)[:, mask]).mean()})
        rows.append(row)
    return rows


def paired(y, P, lo, hi, new_lo, fold, mask, boot=1000, rng=None):
    """Clipped minus original, per auction, averaged over repeats. Bootstrap range over auctions, and a Nadeau-Bengio
    corrected range from the 25 fold-level differences. Neither is a significance test."""
    rng = rng or np.random.default_rng(0)
    idx = np.where(mask)[0]
    cov = lambda l: ((y >= l) & (y <= hi)).astype(float)
    per = {"width_mean_usd": (hi - new_lo) - (hi - lo),
           "width_change_pct_of_point": ((hi - new_lo) - (hi - lo)) / P * 100,
           "coverage_pp": (cov(new_lo) - cov(lo)) * 100}
    rows = []
    for name, d in per.items():
        per_auction = d.mean(0)
        est = per_auction[idx].mean()
        draws = [per_auction[rng.choice(idx, len(idx))].mean() for _ in range(boot)]
        fd = [d[r][mask & (fold[r] == k)].mean() for r in range(len(d)) for k in np.unique(fold[r]) if (mask & (fold[r] == k)).sum() >= 3]
        half = student_t.ppf(0.975, len(fd) - 1) * np.sqrt((1 / len(fd) + 1 / 4) * np.var(fd, ddof=1)) if len(fd) > 2 else np.nan
        rows.append({"metric": name, "difference": est, "bootstrap_low": np.percentile(draws, 2.5),
                     "bootstrap_high": np.percentile(draws, 97.5), "corrected_low": est - half, "corrected_high": est + half})
    return rows


def main():
    dev, _ = ep.load_split()  # holdout part discarded, never used
    dev = dev.assign(band=diag.band_labels(dev))
    y, ob = dev.price.values, dev.openbid.values
    results, pairs, repeats, floor = [], [], [], []
    for scheme, grouped in (("ordinary", False), ("strict", True)):
        floor.append({"validation": scheme, **check_floor(dev, grouped)})
        res, fold = ep.cross_validate(dev, ep.baseline_predictor, grouped)
        b = res["hybrid (current)"]
        P, lo, hi = b["P"], b["LO"], b["HI"]
        new_lo = clip_lower(lo, hi, ob)
        assert np.array_equal(P, b["P"]) and np.array_equal(hi, b["HI"])  # point and upper bound are never touched
        assert (new_lo <= hi).all() and (new_lo >= lo).all()
        groups = [("overall", "all", np.ones(len(dev), bool))]
        groups += [("item", i, (dev.item == i).values) for i in sorted(dev.item.unique())]
        groups += [("opening-bid band", bnd, (dev.band == bnd).values) for bnd in pa.LABELS]
        groups += [("item x band", f"{i} | {bnd}", ((dev.item == i) & (dev.band == bnd)).values)
                   for i in sorted(dev.item.unique()) for bnd in pa.LABELS]
        rng = np.random.default_rng(0)
        for gtype, name, mask in groups:
            if mask.sum() < 5:
                continue
            for row in describe(y, ob, P, lo, hi, new_lo, mask):
                results.append({"validation": scheme, "group_type": gtype, "group": name, "n": int(mask.sum()), **row})
            for row in paired(y, P, lo, hi, new_lo, fold, mask, rng=rng):
                pairs.append({"validation": scheme, "group_type": gtype, "group": name, "n": int(mask.sum()), **row})
        for r in range(len(P)):  # each repeat on its own
            one = describe(y, ob, P[r:r + 1], lo[r:r + 1], hi[r:r + 1], new_lo[r:r + 1], np.ones(len(dev), bool))
            repeats.append({"validation": scheme, "repeat": r, "coverage_original": one[0]["coverage_pct"], "coverage_clipped": one[1]["coverage_pct"],
                            "width_mean_original": one[0]["width_mean_usd"], "width_mean_clipped": one[1]["width_mean_usd"],
                            "lower_changed_pct": one[1]["lower_changed_pct"], "adjust_mean_usd_all": one[1]["adjust_mean_usd_all"]})
    pd.DataFrame(results).round(3).to_csv(HERE / "exp2a_interval_results.csv", index=False)
    pd.DataFrame(pairs).round(3).to_csv(HERE / "exp2a_interval_paired.csv", index=False)
    pd.DataFrame(repeats).round(3).to_csv(HERE / "exp2a_interval_repeats.csv", index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_columns", 30)
    print("floor check:"); print(pd.DataFrame(floor).to_string(index=False))
    print("\nwritten exp2a_interval_results.csv, exp2a_interval_paired.csv, exp2a_interval_repeats.csv")


if __name__ == "__main__":
    main()
