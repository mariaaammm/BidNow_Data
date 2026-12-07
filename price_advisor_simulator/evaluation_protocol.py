"""
Evaluation protocol for the price advisor: a locked holdout, fixed development splits and reports.

    python evaluation_protocol.py holdout           # create holdout_auctions.csv (once)
    python evaluation_protocol.py baseline          # development-set report for the current models
    python evaluation_protocol.py final --confirm   # evaluate on the holdout (once, at the very end)

The holdout is never used for features, tuning, model selection or any other development decision.
The guard in `final` only prevents accidental reruns. It does not make the holdout statistically
independent: it can be bypassed, and a second look at it would no longer be a clean test.
"""
import argparse
import hashlib
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
import pandas as pd
import sklearn
from scipy.stats import t as student_t

import price_advisor as pa

HERE = Path(__file__).parent
HOLDOUT_FILE = HERE / "holdout_auctions.csv"
RESULT_FILE = HERE / "holdout_result.json"
PROTOCOL_FILE = HERE / "dev_protocol.json"
REPORT_FILE = HERE / "dev_baseline_report.csv"
PAIRED_FILE = HERE / "dev_paired_comparison.csv"

HOLDOUT_SHARE = 0.20
HOLDOUT_SALT = "bidnow-holdout-v1"
MAX_TIERS = 3        # price tiers per item
MIN_PER_TIER = 30    # an item gets fewer tiers rather than tiers with fewer auctions than this
DEV_SEED = 1000
DEV_REPEATS = 5
THIRDS = ["low third", "middle third", "high third"]
CARTIER = "Cartier wristwatch"
CARTIER_SEGMENTS = [(0, 200), (200, 500), (500, 1000), (1000, 2000), (2000, np.inf)]
PAIRS = [("hybrid (current)", "previous GB (depth 2)"), ("hybrid (current)", "item median"),
         ("previous GB (depth 2)", "item median")]
BIASED = ("historical baseline: chosen using all auctions, including the holdout; "
          "optimistic, not for decisions")


# ------------------------------------------------------------------ holdout
def price_tiers(a):
    """Item plus price tier (equal-sized thirds of that item's prices; fewer tiers for small items)."""
    label = pd.Series("", index=a.index, dtype=object)
    for item, g in a.groupby("item"):
        tiers = max(1, min(MAX_TIERS, len(g) // MIN_PER_TIER))
        order = g.sort_values(["price", "auctionid"]).index
        tier = pd.Series(np.arange(len(order)) * tiers // len(order), index=order)
        label[g.index] = [f"{item} | tier {tier[i] + 1} of {tiers}" for i in g.index]
    return label


def _hash_key(auction_id):
    return hashlib.sha256(f"{HOLDOUT_SALT}|{auction_id}".encode()).hexdigest()


def make_holdout(a):
    """Take HOLDOUT_SHARE of every item/price-tier group, ordered by a hash of the auction id.
    The result depends only on the auction ids and prices, not on row order or library versions."""
    a = a.assign(stratum=price_tiers(a))
    chosen = []
    for _, g in a.groupby("stratum"):
        k = max(1, round(HOLDOUT_SHARE * len(g)))
        chosen += sorted(g.auctionid, key=_hash_key)[:k]
    h = a[a.auctionid.isin(chosen)][["auctionid", "item", "stratum"]].sort_values("auctionid")
    return h.reset_index(drop=True)


def split_summary(a, holdout):
    s = a.assign(stratum=price_tiers(a))
    s["holdout"] = s.auctionid.isin(holdout.auctionid)
    t = s.groupby("stratum").holdout.agg(auctions="size", holdout="sum").astype(int)
    t["development"] = t.auctions - t.holdout
    return t


def load_split(path=pa.DEFAULT_DATA):
    """Return (development, holdout) auctions. Stops if holdout_auctions.csv no longer matches the data."""
    a = pa.load_auctions(path, keep_id=True)
    if not HOLDOUT_FILE.exists():
        sys.exit("no holdout_auctions.csv yet. Run: python evaluation_protocol.py holdout")
    saved = pd.read_csv(HOLDOUT_FILE)
    if saved.auctionid.tolist() != make_holdout(a).auctionid.tolist():
        sys.exit("holdout_auctions.csv does not match the data. Do not regenerate it casually: "
                 "that would change which auctions are held out.")
    is_holdout = a.auctionid.isin(saved.auctionid)
    by_id = a.sort_values("auctionid").reset_index(drop=True)  # splits then do not depend on file row order
    is_holdout = by_id.auctionid.isin(saved.auctionid)
    return by_id[~is_holdout].reset_index(drop=True), by_id[is_holdout].reset_index(drop=True)


# ------------------------------------------------------------------ metrics
def score(P, y, lo=None, hi=None):
    """Metrics averaged over repeats. P has shape (repeats, n); y has shape (n,)."""
    P = np.atleast_2d(P)
    err = P - y
    log_ratio = np.log(P / y)
    out = {"n": len(y), "MAE": np.abs(err).mean(), "RMSE": np.sqrt((err ** 2).mean(1)).mean(),
           "MedAE": np.median(np.abs(err), axis=1).mean(),
           "MedAPE_pct": 100 * np.median(np.abs(err) / y, axis=1).mean(),
           "MALE": np.abs(log_ratio).mean(), "median_log_ratio": np.median(log_ratio, axis=1).mean(),
           "share_over_pct": 100 * (P > y).mean(), "share_under_pct": 100 * (P < y).mean(),
           "coverage_pct": np.nan, "median_width_ratio": np.nan}
    if lo is not None:
        lo, hi = np.atleast_2d(lo), np.atleast_2d(hi)
        out["coverage_pct"] = 100 * ((y >= lo) & (y <= hi)).mean()
        out["median_width_ratio"] = np.median(hi / lo, axis=1).mean()
    return out


def actual_edges(dev):
    return {item: np.quantile(g.price, [1 / 3, 2 / 3]) for item, g in dev.groupby("item")}


def actual_groups(frame, edges):
    """(type, name, mask) groups that depend only on the actual price."""
    y, groups = frame.price.values, [("overall", "all", np.ones(len(frame), bool))]
    for item in sorted(edges):
        in_item = (frame.item == item).values
        groups.append(("product", item, in_item))
        third = np.digitize(y, edges[item])
        groups += [("actual price third", f"{item} | {name}", in_item & (third == b)) for b, name in enumerate(THIRDS)]
    cartier = (frame.item == CARTIER).values
    groups += [("Cartier actual price", f"${lo:g}-{'' if np.isinf(hi) else f'${hi:g}'}", cartier & (y >= lo) & (y < hi))
               for lo, hi in CARTIER_SEGMENTS]
    return groups


# ------------------------------------------------------------------ cross-validation on the development set
def baseline_predictor(trd, ted):
    """The models compared so far: two item-median baselines, the previous model and the current hybrid."""
    adv = pa.PriceAdvisor().fit(trd)
    X = adv._X(ted.item, ted.duration_days, ted.openbid)
    mu = adv._predict_log(X)
    q = np.array([adv.resid_q[i] for i in ted.item])
    old = pa._legacy_model().fit(adv._X(trd.item, trd.duration_days, trd.openbid), np.log(trd.price.values))
    m1 = trd.groupby("item").price.median()
    m2 = trd.groupby(["item", "duration_days"]).price.median()
    by_days = np.array([m2.get((i, d), m1[i]) for i, d in zip(ted.item, ted.duration_days)])
    return {"item median": (ted.item.map(m1).values, None, None),
            "item+days median": (by_days, None, None),
            "previous GB (depth 2)": (np.exp(old.predict(X)), None, None),
            "hybrid (current)": (np.exp(mu), np.exp(mu + q[:, 0]), np.exp(mu + q[:, 1]))}


def cross_validate(dev, predictor, grouped, repeats=DEV_REPEATS, seed=DEV_SEED):
    """Out-of-fold predictions for every model on the same fixed splits.
    Returns ({model: {P, LO, HI}}, fold) with arrays of shape (repeats, auctions)."""
    n = len(dev)
    fold, seen, res = np.zeros((repeats, n), int), {}, {}
    for r, tr, te in pa._cv_splits(dev, repeats, seed, grouped):
        k = seen[r] = seen.get(r, -1) + 1
        fold[r, te] = k
        for name, (p, lo, hi) in predictor(dev.iloc[tr], dev.iloc[te]).items():
            d = res.setdefault(name, {x: np.full((repeats, n), np.nan) for x in ("P", "LO", "HI")})
            d["P"][r, te] = p
            if lo is not None:
                d["LO"][r, te], d["HI"][r, te] = lo, hi
    return res, fold


def fingerprint(dev):
    """Short hash of which auctions are in each test fold of every development split."""
    h = hashlib.sha256()
    for grouped in (False, True):
        for r, tr, te in pa._cv_splits(dev, DEV_REPEATS, DEV_SEED, grouped):
            h.update(f"{grouped}|{r}|".encode())
            h.update(",".join(map(str, sorted(dev.auctionid.values[te]))).encode())
    return h.hexdigest()[:16]


# ------------------------------------------------------------------ reports
def fold_sd(P, y, fold, mask):
    vals = []
    for r in range(len(P)):
        for k in np.unique(fold[r]):
            m = mask & (fold[r] == k)
            if m.sum() >= 5:
                s = score(P[r:r + 1, m], y[m])
                vals.append((s["MAE"], s["MedAPE_pct"], s["MALE"]))
    return np.std(vals, axis=0, ddof=1)


def report(dev, res, fold, scheme):
    y, edges, rows = dev.price.values, actual_edges(dev), []
    for model, d in res.items():
        has_range = not np.isnan(d["LO"]).all()
        groups = actual_groups(dev, edges)
        pm = d["P"].mean(0)
        for item in sorted(edges):
            in_item = (dev.item == item).values
            third = np.digitize(pm, np.quantile(pm[in_item], [1 / 3, 2 / 3]))
            groups += [("predicted price third", f"{item} | {name}", in_item & (third == b)) for b, name in enumerate(THIRDS)]
        for gtype, name, mask in groups:
            if mask.sum() == 0:
                continue
            row = {"validation": scheme, "model": model, "group_type": gtype, "group": name,
                   **score(d["P"][:, mask], y[mask], d["LO"][:, mask] if has_range else None,
                           d["HI"][:, mask] if has_range else None)}
            if gtype in ("overall", "product"):
                row["fold_sd_MAE"], row["fold_sd_MedAPE_pct"], row["fold_sd_MALE"] = fold_sd(d["P"], y, fold, mask)
            rows.append(row)
    return pd.DataFrame(rows)


def paired_comparisons(dev, res, fold, scheme, boot=2000):
    """Difference in mean absolute log error (first minus second; negative favours the first model).
    Two uncertainty ranges are given, and neither is a significance test:
      bootstrap: resamples test auctions, so it ignores that the models were fitted on overlapping data;
      corrected: Nadeau-Bengio variance from the fold-level differences, which allows for that overlap."""
    y, rng, rows = dev.price.values, np.random.default_rng(0), []
    for first, second in PAIRS:
        ea = np.abs(np.log(res[first]["P"] / y))
        eb = np.abs(np.log(res[second]["P"] / y))
        for gtype, name, mask in actual_groups(dev, actual_edges(dev)):
            if gtype not in ("overall", "product"):
                continue
            d = (ea - eb).mean(0)[mask]
            draws = [d[rng.integers(len(d), size=len(d))].mean() for _ in range(boot)]
            fd = [(ea[r] - eb[r])[mask & (fold[r] == k)].mean() for r in range(len(ea)) for k in np.unique(fold[r])]
            se = np.sqrt((1 / len(fd) + 1 / 4) * np.var(fd, ddof=1))  # 5-fold: test/train size ratio is 1/4
            half = student_t.ppf(0.975, len(fd) - 1) * se
            rows.append({"validation": scheme, "comparison": f"{first} minus {second}", "group": name,
                         "n": int(mask.sum()), "MALE_difference": d.mean(),
                         "bootstrap_low": np.percentile(draws, 2.5), "bootstrap_high": np.percentile(draws, 97.5),
                         "corrected_low": d.mean() - half, "corrected_high": d.mean() + half})
    return pd.DataFrame(rows)


# ------------------------------------------------------------------ commands
def cmd_holdout(args):
    if HOLDOUT_FILE.exists() and not args.force:
        sys.exit(f"{HOLDOUT_FILE.name} already exists and defines the locked holdout. Use --force only to recreate it deliberately.")
    a = pa.load_auctions(pa.DEFAULT_DATA, keep_id=True)
    holdout = make_holdout(a)
    holdout.to_csv(HOLDOUT_FILE, index=False)
    print(f"{len(holdout)} of {len(a)} auctions held out -> {HOLDOUT_FILE.name}")
    print(split_summary(a, holdout).to_string())


def cmd_baseline(args):
    dev, holdout = load_split()
    print(f"development set: {len(dev)} auctions ({dev.item.value_counts().to_dict()}); holdout is not used")
    reports, paired, folds = [], [], {}
    for scheme, grouped in (("ordinary", False), ("strict", True)):
        res, fold = cross_validate(dev, baseline_predictor, grouped)
        reports.append(report(dev, res, fold, scheme))
        paired.append(paired_comparisons(dev, res, fold, scheme))
    rep, par = pd.concat(reports, ignore_index=True), pd.concat(paired, ignore_index=True)
    rep.round(4).to_csv(REPORT_FILE, index=False)
    par.round(4).to_csv(PAIRED_FILE, index=False)
    a = pa.load_auctions(pa.DEFAULT_DATA, keep_id=True)
    protocol = {
        "holdout": {"share": HOLDOUT_SHARE, "salt": HOLDOUT_SALT, "tiers_per_item": f"up to {MAX_TIERS}, at least {MIN_PER_TIER} auctions per tier",
                    "selection": "inside every item/price-tier group, auctions are ordered by sha256(salt|auctionid) and the first 20% are held out",
                    "auctions": len(holdout), "ids_sha256": hashlib.sha256(",".join(map(str, holdout.auctionid)).encode()).hexdigest()[:16]},
        "development": {"auctions": len(dev), "per_item": dev.item.value_counts().to_dict(), "folds": 5, "repeats": DEV_REPEATS,
                        "seed": DEV_SEED, "split_fingerprint": fingerprint(dev),
                        "ordinary": "5-fold, balanced by item", "strict": "5-fold, balanced by item; same item+opening bid never on both sides"},
        "strata": split_summary(a, holdout).to_dict("index"),
        "actual_price_third_edges": {k: [round(float(x), 2) for x in v] for k, v in actual_edges(dev).items()},
        "versions": {"python": sys.version.split()[0], "numpy": np.__version__, "pandas": pd.__version__, "scikit-learn": sklearn.__version__},
    }
    PROTOCOL_FILE.write_text(json.dumps(protocol, indent=2, default=int), encoding="utf-8")
    cols = ["validation", "model", "group", "MAE", "RMSE", "MedAPE_pct", "MALE", "share_over_pct", "coverage_pct", "fold_sd_MedAPE_pct", "fold_sd_MALE"]
    show = rep[(rep.group_type.isin(["overall", "product"])) & (rep.model != "item+days median")]
    print(show[cols].round(3).to_string(index=False))
    print(f"\nwritten: {REPORT_FILE.name}, {PAIRED_FILE.name}, {PROTOCOL_FILE.name}; split fingerprint {protocol['development']['split_fingerprint']}")


def final_holdout(dev, holdout, predictor=baseline_predictor, result_path=RESULT_FILE, force=False):
    """Fit on the development set, score once on the holdout and record the result."""
    if result_path.exists() and not force:
        sys.exit(f"{result_path.name} exists: the holdout was already evaluated. A second look is not a clean test. "
                 "Use --force only if you accept that.")
    y, rows = holdout.price.values, []
    for model, (p, lo, hi) in predictor(dev, holdout).items():
        note = BIASED if model in ("hybrid (current)", "previous GB (depth 2)") else "no model selection involved"
        for gtype, name, mask in actual_groups(holdout, actual_edges(dev)):
            if mask.sum():
                rows.append({"model": model, "group_type": gtype, "group": name, "note": note,
                             **score(p[None, mask], y[mask], None if lo is None else lo[None, mask],
                                     None if hi is None else hi[None, mask])})
    result = {"evaluated_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
              "development_auctions": len(dev), "holdout_auctions": len(holdout),
              "holdout_ids_sha256": hashlib.sha256(",".join(map(str, holdout.auctionid)).encode()).hexdigest()[:16],
              "caution": "Evaluated once. Cartier has few holdout auctions, so its figures are noisy.", "rows": rows}
    result_path.write_text(json.dumps(result, indent=2, default=float), encoding="utf-8")
    return result


def cmd_final(args):
    if not args.confirm:
        sys.exit("this evaluates the locked holdout and should happen once, at the very end. Add --confirm to proceed.")
    dev, holdout = load_split()
    result = final_holdout(dev, holdout, force=args.force)
    print(pd.DataFrame(result["rows"]).query("group_type in ['overall', 'product']")
          [["model", "group", "n", "MAE", "MedAPE_pct", "MALE", "note"]].round(3).to_string(index=False))


def main():
    ap = argparse.ArgumentParser(description="Evaluation protocol: locked holdout and development reports")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("holdout", help="create holdout_auctions.csv").add_argument("--force", action="store_true")
    sub.add_parser("baseline", help="development-set report for the current models")
    f = sub.add_parser("final", help="evaluate on the locked holdout (once)")
    f.add_argument("--confirm", action="store_true")
    f.add_argument("--force", action="store_true")
    args = ap.parse_args()
    {"holdout": cmd_holdout, "baseline": cmd_baseline, "final": cmd_final}[args.cmd](args)


if __name__ == "__main__":
    main()
