"""
Validate the data simulator against the real DEVELOPMENT auctions (the 502 auctions outside the locked holdout).

    python simulator_validation.py

Runs simulator.py in both modes (ml and stats) with seeds 1, 2 and 3, 2000 listings, "now" = 2026-12-01, always on a
copy of auction.csv that contains only development auctions (holdout auctions are left out and never read for their bids).
Same seed and settings give identical files; this is checked for seed 1 in both modes.

Writes to sim_out/:
    validation.csv        real vs simulated, ML mode, seed 1 (the table that `python simulator.py` writes)
    validation_stats.csv  the same for statistics mode
    validation_seeds.csv  mean and spread over the 3 seeds for both modes, with extra bidder and whole-dollar metrics
"""
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
sys.path.insert(0, str(HERE))
import evaluation_protocol as ep  # noqa: E402
import simulator as sim  # noqa: E402

SEEDS, LISTINGS, NOW = (1, 2, 3), 2000, "2026-12-01"
BID_GROUPS = [0, 3, 6, 10, 15, 25, 40, 200]
AMOUNT_BANDS = [0, 10, 100, 500, 1e9]
BAND_NAMES = ["<10", "10-100", "100-500", "500+"]
VALIDATION_KEYS = ["bids per bidder (average)", "share of bidders who bid only once", "share of bids from the top 10% of bidders",
                   "mean bids per auction", "median distinct bidders per auction", "highest bid / final price at 25% of the time",
                   "highest bid / final price at 50% of the time", "highest bid / final price at 75% of the time",
                   "highest bid / final price at 90% of the time", "share of bids in the last day", "share of bids in the last hour",
                   "median bids when opening bid < 25% of typical price", "median bids when opening bid > 60% of typical price",
                   "median opening bid, 3-day auctions", "median opening bid, 7-day auctions"]


def run_sim(data, mode, seed, out):
    r = subprocess.run([sys.executable, str(HERE / "simulator.py"), "--data", str(data), "--mode", mode, "--listings", str(LISTINGS),
                        "--seed", str(seed), "--now", NOW, "--out", str(out)], capture_output=True, text=True)
    if r.returncode != 0 or "all 11 passed" not in r.stdout:
        sys.exit(f"simulator failed ({mode}, seed {seed}):\n{r.stdout[-800:]}{r.stderr[-800:]}")


def whole_pct(bids):
    b = bids[bids >= 1]
    out = {"whole-dollar bids %": 100 * (b == b.round()).mean()}
    for name, grp in b.groupby(pd.cut(b, AMOUNT_BANDS, right=False, labels=BAND_NAMES), observed=True):
        out[f"whole-dollar %, amount {name}"] = 100 * (grp == grp.round()).mean()
    return out


def bidder_metrics(per_auction):
    out = {"bidders per auction (mean)": per_auction.nb.mean(), "bidders per auction (p90)": per_auction.nb.quantile(0.9),
           "single-bidder auctions %": 100 * (per_auction.nb == 1).mean()}
    for k, v in per_auction.groupby(pd.cut(per_auction.n, BID_GROUPS), observed=True).nb.mean().items():
        out[f"bidders, {k.left + 1}-{k.right} bids"] = v
    return out


def main():
    dev, _ = ep.load_split()
    raw = pd.read_csv(HERE / "auction.csv", encoding="utf-8-sig")
    tmp = Path(tempfile.mkdtemp())
    data = tmp / "auction_dev.csv"
    raw[raw.auctionid.isin(dev.auctionid)].to_csv(data, index=False)
    real = sim.load_real(data)
    print(f"development auctions: {real.auctionid.nunique()}, bids: {len(real)}")

    ra = real.groupby("auctionid").agg(n=("bid", "size"), nb=("bidder", "nunique"))
    real_m = {**bidder_metrics(ra), **whole_pct(real.bid)}

    runs, same_seed = {}, {}
    for mode in ("ml", "stats"):
        for seed in SEEDS:
            runs[(mode, seed)] = tmp / f"{mode}_{seed}"
            run_sim(data, mode, seed, runs[(mode, seed)])
        again = tmp / f"{mode}_1_again"
        run_sim(data, mode, 1, again)
        same_seed[mode] = all((again / f).read_bytes() == (runs[(mode, 1)] / f).read_bytes()
                              for f in ("users.csv", "listings.csv", "bids.csv", "validation.csv"))
        print(f"{mode}: same seed gives identical files: {same_seed[mode]}")

    out = HERE / "sim_out"
    out.mkdir(exist_ok=True)
    (out / "validation.csv").write_bytes((runs[("ml", 1)] / "validation.csv").read_bytes())
    (out / "validation_stats.csv").write_bytes((runs[("stats", 1)] / "validation.csv").read_bytes())

    real_val = pd.read_csv(runs[("ml", 1)] / "validation.csv").set_index("metric").real
    table = pd.DataFrame({"real": pd.concat([pd.Series(real_m), real_val[~real_val.index.isin(real_m)]])})
    for mode in ("ml", "stats"):
        cols = []
        for seed in SEEDS:
            d = runs[(mode, seed)]
            L, B = pd.read_csv(d / "listings.csv"), pd.read_csv(d / "bids.csv")
            v = pd.read_csv(d / "validation.csv").set_index("metric")
            closed = L[(L.status == "closed") & (L.price_basis == "data")].listing_id
            per = B[B.listing_id.isin(closed)].groupby("listing_id").agg(n=("bid_id", "size"), nb=("bidder_id", "nunique"))
            m = {**bidder_metrics(per), **whole_pct(B.amount)}
            m.update({k: v.loc[k, "simulated"] for k in VALIDATION_KEYS + [i for i in v.index if i.startswith("median final price")]})
            cols.append(pd.Series(m))
        allseeds = pd.concat(cols, axis=1)
        table[f"{mode} mean"], table[f"{mode} sd"] = allseeds.mean(axis=1), allseeds.std(axis=1)
    table.index.name = "metric"
    table.round(4).to_csv(out / "validation_seeds.csv")
    pd.set_option("display.width", 200)
    print(table.round(3).to_string())
    if not all(same_seed.values()):
        sys.exit("reproducibility check failed")


if __name__ == "__main__":
    main()
