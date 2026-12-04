"""
Experiment 2A, stage 1 (diagnostic only): how often does the unchanged hybrid predict below the opening bid?

    python experiments/experiment2a_diagnostic.py

Uses the fixed development splits of evaluation_protocol.py and the baseline's own point predictions and 80% ranges.
Nothing is clipped or changed. The locked holdout is never loaded.
"""
import numpy as np
import pandas as pd

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the project folder holds price_advisor.py and evaluation_protocol.py

import evaluation_protocol as ep
import price_advisor as pa

HERE = Path(__file__).resolve().parent


def band_labels(dev):
    """Opening bid relative to the item's typical (median) price, using the same bands as the price advisor's evidence."""
    rel = dev.openbid / dev.item.map(dev.groupby("item").price.median())
    return pd.Series(np.array(pa.LABELS)[np.searchsorted(pa.EDGES[1:-1], rel.values, side="left")], index=dev.index)


def summarize(dev, P, LO, mask):
    """Shares and gaps, averaged over the repeats; P and LO have shape (repeats, auctions)."""
    ob = dev.openbid.values[mask]
    p, lo = P[:, mask], LO[:, mask]
    below_p, below_lo = p < ob, lo < ob
    out = {"n": int(mask.sum()), "point_below_pct": 100 * below_p.mean(), "lower_below_pct": 100 * below_lo.mean(),
           "point_below_sd_over_repeats": 100 * below_p.mean(axis=1).std(ddof=1),
           "auctions_below_in_every_repeat": int(below_p.all(axis=0).sum()), "auctions_below_in_some_repeat": int(below_p.any(axis=0).sum())}
    for name, below, x in (("point", below_p, p), ("lower", below_lo, lo)):
        gap = np.broadcast_to(ob, x.shape)[below] - x[below]
        pct = gap / np.broadcast_to(ob, x.shape)[below] * 100
        out.update({f"{name}_gap_mean_usd": gap.mean() if gap.size else np.nan, f"{name}_gap_median_usd": np.median(gap) if gap.size else np.nan,
                    f"{name}_gap_mean_pct_of_openbid": pct.mean() if gap.size else np.nan,
                    f"{name}_gap_median_pct_of_openbid": np.median(pct) if gap.size else np.nan})
    return out


def main():
    dev, _ = ep.load_split()  # the holdout part is discarded and never used
    dev = dev.assign(band=band_labels(dev))
    rows = []
    for scheme, grouped in (("ordinary", False), ("strict", True)):
        res, _fold = ep.cross_validate(dev, ep.baseline_predictor, grouped)
        base = res["hybrid (current)"]
        P, LO, HI = base["P"], base["LO"], base["HI"]
        groups = [("overall", "all", np.ones(len(dev), bool))]
        groups += [("item", it, (dev.item == it).values) for it in sorted(dev.item.unique())]
        groups += [("opening-bid band", b, (dev.band == b).values) for b in pa.LABELS]
        groups += [("item x band", f"{it} | {b}", ((dev.item == it) & (dev.band == b)).values)
                   for it in sorted(dev.item.unique()) for b in pa.LABELS]
        for gtype, name, mask in groups:
            if mask.sum() < 5:
                continue
            row = {"validation": scheme, "group_type": gtype, "group": name, **summarize(dev, P, LO, mask)}
            row["whole_range_below_pct"] = 100 * (HI[:, mask] < dev.openbid.values[mask]).mean()
            rows.append(row)
    out = pd.DataFrame(rows)
    out.drop(columns=[c for c in out if c.startswith("_")]).round(3).to_csv(HERE / "exp2a_diagnostic.csv", index=False)
    show = ["validation", "group", "n", "point_below_pct", "lower_below_pct", "whole_range_below_pct", "point_gap_median_usd",
            "point_gap_median_pct_of_openbid", "lower_gap_median_usd"]
    pd.set_option("display.width", 250)
    print(out[out.group_type.isin(["overall", "item", "opening-bid band"])][show].round(2).to_string(index=False))
    print("\nwritten exp2a_diagnostic.csv")


if __name__ == "__main__":
    main()
