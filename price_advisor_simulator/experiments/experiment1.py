"""
Experiment 1: target transformation and loss function, on the development set only.

    python experiments/experiment1.py

Every candidate is fitted on exactly the same fixed development splits as the baseline (evaluation_protocol.py),
so differences are paired. The locked holdout is never loaded. Nothing here changes price_advisor.py or the saved model.

Decision rule, written before running: a candidate replaces the hybrid only if it lowers MALE in both the ordinary and the
strict test, the corrected range of that paired difference excludes zero in both, MedAPE is not worse in either, and it is not
clearly worse for any item, for expensive Cartier auctions or in the over/under balance.
"""
import warnings

import numpy as np
import pandas as pd
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.linear_model import QuantileRegressor
from sklearn.preprocessing import StandardScaler
from scipy.stats import t as student_t

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))  # the project folder holds price_advisor.py and evaluation_protocol.py

import evaluation_protocol as ep
import price_advisor as pa

warnings.filterwarnings("ignore")
HERE = Path(__file__).resolve().parent
TARGETS = {"log": (np.log, np.exp), "sqrt": (np.sqrt, np.square)}


class RidgeInteractions(pa._RidgeInteractions):
    """The current linear model, with the target transform made explicit (log = unchanged behaviour)."""

    def __init__(self, alpha=3.0, inverse=np.exp):
        super().__init__(alpha)
        self.inverse = inverse

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        self.item_cols_ = [c for c in X.columns if c.startswith("is_")]
        price = self.inverse(np.asarray(y))
        self.typical_ = {c: float(np.median(price[X[c].values == 1])) for c in self.item_cols_}
        D = self._design(X)
        self.scaler_ = StandardScaler().fit(D)
        self.ridge_ = pa.Ridge(alpha=self.alpha).fit(self.scaler_.transform(D), y)
        return self


class MedianLinear(RidgeInteractions):
    """Same design as the Ridge model, fitted by median (absolute error) regression with a small L1 penalty."""

    def fit(self, X, y):
        X = X.reset_index(drop=True)
        self.item_cols_ = [c for c in X.columns if c.startswith("is_")]
        price = self.inverse(np.asarray(y))
        self.typical_ = {c: float(np.median(price[X[c].values == 1])) for c in self.item_cols_}
        D = self._design(X)
        self.scaler_ = StandardScaler().fit(D)
        self.ridge_ = QuantileRegressor(quantile=0.5, alpha=0.005, solver="highs").fit(self.scaler_.transform(D), y)
        return self


def gb(loss, **kw):
    return GradientBoostingRegressor(loss=loss, n_estimators=150, max_depth=1, learning_rate=0.05,
                                     subsample=0.8, random_state=0, **kw)


# name -> (target, factory); the baseline components are built exactly as price_advisor._new_models() builds them
COMPONENTS = {
    "GB huber": ("log", lambda: gb("huber")),
    "Ridge": ("log", lambda: RidgeInteractions(3.0, np.exp)),
    "GB absolute error": ("log", lambda: gb("absolute_error")),
    "GB squared error": ("log", lambda: gb("squared_error")),
    "GB huber alpha 0.7": ("log", lambda: gb("huber", alpha=0.7)),
    "Median regression": ("log", lambda: MedianLinear(inverse=np.exp)),
    "GB huber (sqrt)": ("sqrt", lambda: gb("huber")),
    "Ridge (sqrt)": ("sqrt", lambda: RidgeInteractions(3.0, np.square)),
}
HYBRIDS = {
    "BASELINE hybrid (GB huber + Ridge)": ["GB huber", "Ridge"],
    "A hybrid: GB absolute error": ["GB absolute error", "Ridge"],
    "B hybrid: GB squared error": ["GB squared error", "Ridge"],
    "C hybrid: GB huber alpha 0.7": ["GB huber alpha 0.7", "Ridge"],
    "D hybrid: median regression": ["GB huber", "Median regression"],
    "E hybrid: A + D": ["GB absolute error", "Median regression"],
    "F hybrid: sqrt target": ["GB huber (sqrt)", "Ridge (sqrt)"],
}
BASE = "BASELINE hybrid (GB huber + Ridge)"


def predictor(trd, ted):
    adv = pa.PriceAdvisor()
    adv.items = sorted(trd.item.unique())
    Xtr, Xte = adv._X(trd.item, trd.duration_days, trd.openbid), adv._X(ted.item, ted.duration_days, ted.openbid)
    raw, out = {}, {}
    for name, (target, make) in COMPONENTS.items():
        fwd, inv = TARGETS[target]
        raw[name] = make().fit(Xtr, fwd(trd.price.values)).predict(Xte)
        out["component: " + name] = (inv(raw[name]), None, None)
    for name, parts in HYBRIDS.items():
        inv = TARGETS[COMPONENTS[parts[0]][0]][1]
        out[name] = (inv(np.mean([raw[p] for p in parts], axis=0)), None, None)
    return out


def ape(P, y):
    return np.abs(P - y) / y


def paired(dev, res, fold, scheme, boot=1000):
    """Candidate minus baseline for MALE and MedAPE (negative = candidate better), with a bootstrap range over auctions
    and a Nadeau-Bengio corrected range built from the 25 fold-level differences. Neither is a significance test."""
    y, rng, rows = dev.price.values, np.random.default_rng(0), []
    groups = [g for g in ep.actual_groups(dev, ep.actual_edges(dev)) if g[0] in ("overall", "product", "Cartier actual price")]
    base = res[BASE]["P"]
    for name in HYBRIDS:
        if name == BASE:
            continue
        P = res[name]["P"]
        for gtype, group, mask in groups:
            if mask.sum() < 8:
                continue
            idx = np.where(mask)[0]
            for metric in ("MALE", "MedAPE"):
                if metric == "MALE":
                    f = lambda i: (np.abs(np.log(P[:, i] / y[i])) - np.abs(np.log(base[:, i] / y[i]))).mean()
                    ff = lambda m: (np.abs(np.log(P[r][m] / y[m])) - np.abs(np.log(base[r][m] / y[m]))).mean()
                else:
                    f = lambda i: (np.median(ape(P[:, i], y[i]), axis=1) - np.median(ape(base[:, i], y[i]), axis=1)).mean() * 100
                    ff = lambda m: (np.median(ape(P[r][m], y[m])) - np.median(ape(base[r][m], y[m]))) * 100
                est = f(idx)
                draws = [f(rng.choice(idx, len(idx))) for _ in range(boot)]
                fd = []
                for r in range(len(P)):
                    for k in np.unique(fold[r]):
                        m = mask & (fold[r] == k)
                        if m.sum() >= 3:
                            fd.append(ff(m))
                se = np.sqrt((1 / len(fd) + 1 / 4) * np.var(fd, ddof=1))
                half = student_t.ppf(0.975, len(fd) - 1) * se
                rows.append({"validation": scheme, "candidate": name, "group": group, "n": len(idx), "metric": metric,
                             "difference": est, "bootstrap_low": np.percentile(draws, 2.5), "bootstrap_high": np.percentile(draws, 97.5),
                             "corrected_low": est - half, "corrected_high": est + half})
    return pd.DataFrame(rows)


def main():
    dev, _ = ep.load_split()  # the holdout part is discarded here and never used
    reports, pairs = [], []
    for scheme, grouped in (("ordinary", False), ("strict", True)):
        res, fold = ep.cross_validate(dev, predictor, grouped)
        if scheme == "ordinary":  # the baseline here must be the protocol's hybrid, to the last digit
            ref, _ = ep.cross_validate(dev, ep.baseline_predictor, False)
            same = np.nanmax(np.abs(ref["hybrid (current)"]["P"] - res[BASE]["P"]))
            print(f"baseline reproduces the protocol's hybrid: max abs difference {same:.2e}")
        reports.append(ep.report(dev, res, fold, scheme))
        pairs.append(paired(dev, res, fold, scheme))
        print(scheme, "done")
    rep, par = pd.concat(reports, ignore_index=True), pd.concat(pairs, ignore_index=True)
    main_types = ["overall", "product"]
    rep[rep.group_type.isin(main_types)].round(4).to_csv(HERE / "exp1_results.csv", index=False)
    rep[~rep.group_type.isin(main_types)].round(4).to_csv(HERE / "exp1_segments.csv", index=False)
    par.round(4).to_csv(HERE / "exp1_paired.csv", index=False)
    print("written exp1_results.csv, exp1_segments.csv, exp1_paired.csv")


if __name__ == "__main__":
    main()
