"""
Automatic checks for the whole project. Run:   python test_project.py
Takes about 1-2 minutes. Prints PASS/FAIL per check and exits with an error if anything fails.
"""
import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).parent
PY = sys.executable
results = []


def check(name, ok, detail=""):
    results.append(ok)
    print(f"{'PASS' if ok else 'FAIL'}  {name}" + (f"   ({detail})" if detail and not ok else ""))


def run(*args, cwd=HERE):
    return subprocess.run([PY, *map(str, args)], cwd=cwd, capture_output=True, text=True, timeout=900)


def main():
    # the tests retrain with --no-eval, which rewrites the reports and the saved models: put the real ones back afterwards
    protected = ("price_advisor_report.json", "live_forecast_report.json", "model.joblib", "live_model.joblib")
    keep = {HERE / f: (HERE / f).read_bytes() for f in protected if (HERE / f).exists()}
    try:
        run_checks()
    finally:
        for f, data in keep.items():
            f.write_bytes(data)


def run_checks():
    tmp = Path(tempfile.mkdtemp())

    # ---- loading real and Excel-style data
    import price_advisor as pa
    a = pa.load_auctions(HERE / "auction.csv")
    check("real data: 628 auctions, 3 items", len(a) == 628 and a.item.nunique() == 3, f"{len(a)}")

    # Routine tests never fit or score on the locked holdout: every training, evaluation and simulator run below uses
    # the 502 development auctions only (the holdout ids are used just to leave those auctions out).
    import evaluation_protocol as ep
    dev, _ = ep.load_split()
    dev_csv = tmp / "auction_dev.csv"
    pd.read_csv(HERE / "auction.csv", encoding="utf-8-sig").pipe(lambda d: d[d.auctionid.isin(dev.auctionid)]).to_csv(dev_csv, index=False)

    rng = np.random.default_rng(0)
    rows = "\r\n".join(f"Bike;{rng.choice([3, 5, 7])};{str(round(rng.uniform(1, 20), 2)).replace('.', ',')};"
                       f"{str(round(rng.uniform(80, 200), 2)).replace('.', ',')}" for _ in range(30))
    f = tmp / "excel.csv"
    f.write_text("﻿item;duration_days;openbid;price\r\n" + rows, encoding="utf-8")
    e = pa.load_auctions(f)
    check("Excel CSV (BOM, ';', decimal comma) loads all rows", len(e) == 30 and e.price.mean() > 80, f"{len(e)}")
    (tmp / "empty.csv").write_text("item,duration_days,openbid,price\n")
    try:
        pa.load_auctions(tmp / "empty.csv")
        check("header-only file gives a clear error", False)
    except ValueError:
        check("header-only file gives a clear error", True)

    # ---- price advisor
    r = run("price_advisor.py", "train", "--no-eval", "--data", dev_csv)
    check("price advisor trains", r.returncode == 0, r.stderr[-300:])
    out = json.loads(run("price_advisor.py", "predict", "--item", "Xbox game console", "--days", 7, "--openbid", 9.99).stdout)
    lo, hi = out["range_80pct"]
    check("prediction is sensible (range contains estimate, tip present)",
          lo <= out["expected_final_price"] <= hi and out["suggested_opening_bid"] > 0 and out["tip"])
    for bad in (["--days", "-3", "--openbid", "5"], ["--days", "7", "--openbid", "-1"]):
        r = run("price_advisor.py", "predict", "--item", "Xbox game console", *bad)
        check(f"rejects bad input {bad}", r.returncode != 0 and "Traceback" not in r.stderr)
    r = run("price_advisor.py", "predict", "--item", "Nonexistent", "--days", 7, "--openbid", 5)
    check("unknown item gives a clear error", r.returncode != 0 and "unknown item" in r.stderr)

    # ---- price advisor quality, honesty of ranges, new model internals (one repeat of each validation, ~30 s)
    full = dev  # development auctions only
    for grouped in (False, True):
        tag = "strict (unseen opening bids)" if grouped else "ordinary"
        rep = pa.evaluate(full, repeats=1, seed=5, grouped=grouped)
        o = rep["overall"]
        check(f"advisor beats the item-median baseline on mean error and RMSE, {tag}",
              o["model"]["MAE"] < o["base_item"]["MAE"] and o["model"]["RMSE"] < o["base_item"]["RMSE"],
              f"{o['model']['MAE']} vs {o['base_item']['MAE']}")
        lo_ok = 68 <= o["range_coverage_pct"] <= 90 if grouped else 74 <= o["range_coverage_pct"] <= 90
        check(f"80% range coverage is in a plausible band, {tag}", lo_ok, f"{o['range_coverage_pct']}%")
    adv = pa.PriceAdvisor().fit(full)
    new_ob = adv.predict("Cartier wristwatch", 7, 123.45)  # an opening bid never seen in the data
    check("opening bid never seen in training still gives an ordered, positive range",
          0 < new_ob["range_80pct"][0] <= new_ob["expected_final_price"] <= new_ob["range_80pct"][1])
    lo_p, hi_p = adv.predict("Palm Pilot M515 PDA", 7, 1), adv.predict("Cartier wristwatch", 7, 1)
    check("Cartier range is much wider than Palm Pilot range (items have their own spread)",
          hi_p["range_80pct"][1] / hi_p["range_80pct"][0] > 2 * lo_p["range_80pct"][1] / lo_p["range_80pct"][0])
    import joblib
    joblib.dump(adv, tmp / "m.joblib")
    check("trained advisor survives save and load with identical predictions",
          joblib.load(tmp / "m.joblib").predict("Xbox game console", 7, 9.99) == adv.predict("Xbox game console", 7, 9.99))
    one_group = pd.DataFrame({"item": ["X"] * 40, "duration_days": [7] * 40, "openbid": [1.0] * 40,
                              "price": np.linspace(10, 30, 40)})
    check("advisor fits when every auction has the same opening bid (no crash in the strict-range step)",
          pa.PriceAdvisor().fit(one_group).predict("X", 7, 1.0)["expected_final_price"] > 0)

    # ---- opening-bid floor on the lower end of the range (only the lower end may change)
    def raw_range(m, item, days, ob):
        mu = float(m._predict_log(m._X([item], [days], [ob]))[0])
        e, (ql, qh) = np.exp(mu), m.resid_q[item]
        return e, min(np.exp(mu + ql), e), max(np.exp(mu + qh), e)

    item, days = "Cartier wristwatch", 7
    e, lo0, hi0 = raw_range(adv, item, days, 1.0)
    inside, below, above = (lo0 + hi0) / 2, lo0 * 0.5, 1e6  # far above anything the model would predict
    out = adv.predict(item, days, inside)
    check("floor: lower end is raised to the opening bid when it is below it",
          out["range_80pct"][0] == round(inside, 2) and out["range_80pct"][0] > round(lo0, 2))
    out2 = adv.predict(item, days, below)
    check("floor: lower end is unchanged when already above the opening bid", out2["range_80pct"][0] == round(raw_range(adv, item, days, below)[1], 2))
    out3 = adv.predict(item, days, above)
    e3, lo3, hi3 = raw_range(adv, item, days, above)
    check("floor: opening bid above the whole range gives lower end = upper end, never above it",
          out3["range_80pct"][0] == out3["range_80pct"][1] == round(hi3, 2))
    grid = [(i, d, ob) for i in adv.items for d in (3, 5, 7) for ob in (0.01, 1, 9.99, 50, 150, 300, 600, 1500)]
    same_point = same_high = valid = never_lower = True
    for i, d, ob in grid:
        o, (e_, l_, h_) = adv.predict(i, d, ob), raw_range(adv, i, d, ob)
        same_point &= o["expected_final_price"] == round(e_, 2)
        same_high &= o["range_80pct"][1] == round(h_, 2)
        valid &= o["range_80pct"][0] <= o["range_80pct"][1]
        never_lower &= o["range_80pct"][0] >= round(l_, 2)
    check(f"floor: point prediction and upper end never change ({len(grid)} item/length/opening-bid cases)", same_point and same_high)
    check("floor: range is always valid (lower <= upper) and the lower end is never lowered", valid and never_lower)
    broken = pd.DataFrame({"item": ["X"] * 40, "duration_days": [7] * 40, "openbid": [30.0] * 40, "price": np.linspace(10, 29, 40)})
    check("floor is skipped when the training data breaks 'price >= opening bid'",
          not pa.PriceAdvisor().fit(broken).price_floor_holds and adv.price_floor_holds)
    old = joblib.load(HERE / "model.joblib")
    check("a model saved before this change still loads and predicts",
          old.predict("Xbox game console", 7, 9.99)["expected_final_price"] > 0)

    # ---- live forecast
    r = run("live_forecast.py", "train", "--data", dev_csv)
    check("live forecast trains", r.returncode == 0, r.stderr[-300:])
    r = run("live_forecast.py", "predict", "--item", "Xbox game console", "--days", 7, "--openbid", 0,
            "--elapsed", 3, "--high", 0, "--bids", 0)
    check("live forecast handles zero bids / zero opening bid", r.returncode == 0 and "expected_final_price" in r.stdout, r.stderr[-300:])
    r = run("live_forecast.py", "predict", "--item", "Xbox game console", "--days", 7, "--openbid", 1,
            "--elapsed", -1, "--high", 5, "--bids", 2)
    check("live forecast rejects negative input", r.returncode != 0 and "Traceback" not in r.stderr)

    # ---- simulator: integrity (the simulator itself stops if its 11 checks fail), reproducibility, bad arguments
    outs = {}
    for name, extra in {"stats": ["--mode", "stats"], "ml": ["--mode", "ml", "--categories", "categories.json"]}.items():
        for rep in (1, 2):
            d = tmp / f"{name}{rep}"
            r = run("simulator.py", *extra, "--data", dev_csv, "--listings", 400, "--seed", 5, "--now", "2026-11-27", "--out", d)
            check(f"simulator {name}: runs and passes its 11 integrity checks (run {rep})",
                  r.returncode == 0 and "all 11 passed" in r.stdout, (r.stderr or r.stdout)[-300:])
            outs[(name, rep)] = d
        same = all((outs[(name, 1)] / x).read_bytes() == (outs[(name, 2)] / x).read_bytes()
                   for x in ("users.csv", "listings.csv", "bids.csv"))
        check(f"simulator {name}: same seed gives identical files", same)
    L = pd.read_csv(outs[("ml", 1)] / "listings.csv")
    check("assumed categories are marked price_basis='assumed'",
          set(L.price_basis) == {"data", "assumed"} and (L[L.price_basis == "assumed"].item.nunique() >= 3))
    check("closed auctions have winner and final price; active ones do not",
          L[L.status == "closed"].final_price.notna().all() and L[L.status == "active"].final_price.isna().all())
    for bad in (["--users", 5], ["--listings", 0], ["--days", 0], ["--real-share", 2]):
        r = run("simulator.py", "--mode", "stats", "--data", dev_csv, *bad, "--out", tmp / "bad")
        check(f"simulator rejects {bad}", r.returncode != 0 and "Traceback" not in r.stderr)
    d = tmp / "small"
    r = run("simulator.py", "--mode", "stats", "--data", dev_csv, "--users", 100, "--listings", 200, "--out", d)
    check("simulator works with the smallest allowed user pool (no endless loop)", r.returncode == 0, r.stderr[-300:])
    badcat = tmp / "badcat.json"
    badcat.write_text(json.dumps({"categories": {"X": {"like": "Nope", "median_price": 5, "price_sigma": .5, "weight": 1}}}))
    r = run("simulator.py", "--mode", "stats", "--data", dev_csv, "--categories", badcat, "--out", tmp / "bad2")
    check("bad categories.json gives a clear error", r.returncode != 0 and "Traceback" not in r.stderr and "like" in r.stderr)

    # ---- model quality guards (stop silent regressions). Needs a bigger run: with few listings the medians are noise.
    d = tmp / "quality"
    r = run("simulator.py", "--mode", "ml", "--data", dev_csv, "--listings", 2000, "--seed", 5, "--now", "2026-11-27", "--out", d)
    v = pd.read_csv(d / "validation.csv").set_index("metric")
    r50 = v.loc["highest bid / final price at 50% of the time"]
    check("ML mode: price-over-time is close to real at 50% of the time", abs(r50.real - r50.simulated) < 0.12,
          f"{r50.real} vs {r50.simulated}")
    v3 = v.loc["median opening bid, 3-day auctions"]
    check("ML mode: 3-day opening bids are realistic (not ~10)", v3.simulated > 50, f"{v3.simulated}")

    # ---- evaluation protocol: locked holdout, fixed development splits, once-only guard
    result_before = ep.RESULT_FILE.read_bytes() if ep.RESULT_FILE.exists() else None  # must be identical after the tests
    full = pa.load_auctions(HERE / "auction.csv", keep_id=True)
    check("keep_id adds unique auction ids and leaves the other columns unchanged",
          full.auctionid.is_unique and full.drop(columns="auctionid").equals(a))
    saved = pd.read_csv(ep.HOLDOUT_FILE)
    shuffled = full.sample(frac=1, random_state=4).reset_index(drop=True)
    check("holdout is reproducible and independent of row order",
          ep.make_holdout(full).auctionid.tolist() == saved.auctionid.tolist() == ep.make_holdout(shuffled).auctionid.tolist())
    dev, _ = ep.load_split()  # the held-out part is discarded; routine tests only compare auction ids, never prices
    check("development and holdout are disjoint and cover all 628 auctions",
          set(dev.auctionid) | set(saved.auctionid) == set(full.auctionid) and not set(dev.auctionid) & set(saved.auctionid)
          and len(dev) + len(saved) == 628)
    tiers = ep.split_summary(full, saved)
    check("every item/price-tier group has at least 9 holdout and 36 development auctions",
          tiers.holdout.min() >= 9 and tiers.development.min() >= 36, f"{tiers.holdout.min()}/{tiers.development.min()}")
    check("holdout share is about 20% for every item",
          all(abs(s - 0.2) < 0.01 for s in (saved.item.value_counts() / full.item.value_counts())))
    check("development split fingerprint is stable and matches dev_protocol.json",
          ep.fingerprint(dev) == ep.fingerprint(dev.sample(frac=1, random_state=1).sort_values("auctionid").reset_index(drop=True))
          == json.loads(ep.PROTOCOL_FILE.read_text())["development"]["split_fingerprint"])
    res, _ = ep.cross_validate(dev, ep.baseline_predictor, False, repeats=1)
    adv = pa.evaluate(dev, repeats=1, seed=ep.DEV_SEED)["overall"]["model"]
    harness = ep.score(res["hybrid (current)"]["P"], dev.price.values)
    check("harness and price_advisor.evaluate agree on the hybrid (one repeat, same splits)",
          abs(harness["MedAPE_pct"] - adv["median_abs_pct_err"]) < 0.06 and abs(harness["MAE"] - adv["MAE"]) < 0.01,
          f"{harness['MedAPE_pct']:.2f} vs {adv['median_abs_pct_err']}, {harness['MAE']:.2f} vs {adv['MAE']}")
    r = run("evaluation_protocol.py", "final")
    check("final refuses to run without --confirm", r.returncode != 0 and "--confirm" in (r.stdout + r.stderr))
    # The final holdout evaluation is never run here. These checks only look at its guards and at the protected files.
    h = run("evaluation_protocol.py", "final", "--help")
    check("final holdout evaluation is still available (final --confirm)",
          h.returncode == 0 and "--confirm" in h.stdout and callable(ep.final_holdout))
    existing = tmp / "holdout_result.json"
    existing.write_text('{"placeholder": true}', encoding="utf-8")
    try:
        ep.final_holdout(dev, dev.iloc[:0], result_path=existing)  # empty holdout frame: nothing could be scored anyway
        refused = False
    except SystemExit:
        refused = True
    check("once-only guard refuses a second holdout evaluation (nothing scored)",
          refused and existing.read_text(encoding="utf-8") == '{"placeholder": true}')
    check("results are labelled as a historical, biased baseline for the hybrid", "historical" in ep.BIASED and "optimistic" in ep.BIASED)
    after = ep.RESULT_FILE.read_bytes() if ep.RESULT_FILE.exists() else None
    check("the tests did not create, change or delete holdout_result.json", after == result_before)

    # ---- simulator: bidder counts by auction size and whole-dollar bids (development auctions only, never holdout outcomes)
    import simulator as sm
    real_dev = sm.load_real(dev_csv)
    pd_ = sm.fit_params(real_dev)
    when = pd.Timestamp("2026-11-27", tz="UTC")
    per = real_dev.groupby("auctionid").agg(n=("bid", "size"), nb=("bidder", "nunique"))
    u_, l_, b_ = sm.simulate(pd_, 300, 30, 5, when)
    nb = b_.groupby("listing_id").agg(n=("bid_id", "size"), nb=("bidder_id", "nunique"))
    check("simulated auctions keep valid bidder sets: 2+ bidders when 2+ bids, never more bidders than bids",
          bool(((nb.n < 2) | (nb.nb >= 2)).all() and (nb.nb <= nb.n).all() and all(ok for _, ok in sm.check_integrity(u_, l_, b_, when))))
    target = pd_["whole_share"]
    b10 = real_dev.bid[real_dev.bid.between(10, 100, inclusive="left")]
    check("whole-dollar share is estimated from the development bids",
          abs(target[1] - (b10 == b10.round()).mean()) < 1e-9 and 0 < target.min() and target.max() < 1, f"{target.round(3)}")
    rng_, rr = np.random.default_rng(0), np.random.default_rng(1)
    ladders = [sm.bid_path(rng_, int(rng_.integers(2, 40)), ob, ob + float(rng_.uniform(5, 600)), target, rr)
               for ob in rng_.choice([0.01, 1, 9.99, 25, 99, 100.5], 300)]
    first_ok = all(a[0] >= 0.01 for a in ladders)
    steps_ok = all(all(a[i] - a[i - 1] >= sm.min_increment(a[i - 1]) - 1e-9 for i in range(1, len(a))) for a in ladders)
    allb = np.concatenate([a for a in ladders])
    share = float(np.mean(allb[allb >= 1] == np.round(allb[allb >= 1])))
    check("rounded bid ladders keep the minimum step and rise strictly", first_ok and steps_ok)
    check("share of whole-dollar bids is near the real share, and cents-only bids are almost never whole",
          0.6 < share < 0.95 and np.mean(np.concatenate([sm.bid_path(np.random.default_rng(i), 12, 5.0, 300.0)[1:-1] for i in range(100)]) % 1 == 0) < 0.1,
          f"{share:.2f}")
    ob_fixed = sm.bid_path(np.random.default_rng(9), 8, 99.5, 250.0, target, np.random.default_rng(2))
    check("no bid is below the opening bid", ob_fixed[0] >= 99.5 and min(ob_fixed) >= 99.5)
    q = dict(pd_); q["whole_share"] = None
    _, la, _ = sm.simulate(pd_, 600, 30, 5, when)
    _, lb, _ = sm.simulate(q, 600, 30, 5, when)
    la, lb = la.set_index("listing_id"), lb.set_index("listing_id")
    cl = la.status == "closed"
    change = (la.final_price[cl] - lb.final_price[cl]) / lb.final_price[cl]
    check("rounding changes only bid amounts: same bid counts and opening bids, final prices move by under 1% on average",
          bool((la.n_bids == lb.n_bids).all() and (la.start_price == lb.start_price).all() and abs(change.mean()) < 0.01), f"{100 * change.mean():.3f}%")

    n_bad = results.count(False)
    print(f"\n{len(results) - n_bad}/{len(results)} checks passed")
    sys.exit(1 if n_bad else 0)


if __name__ == "__main__":
    main()
