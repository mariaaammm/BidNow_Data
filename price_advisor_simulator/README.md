# BidNow – Price Advisor and Auction Data Simulator

BidNow is an online auction marketplace project. This folder holds the work of its Data team:

- a **Price Advisor** that predicts the final price of an auction (with an 80% range and a suggested opening bid) from the item, the auction length and the opening bid;
- a **live forecast** that updates that prediction while an auction is running;
- an **auction data simulator** that generates realistic fake users, listings and bids for development, a PostgreSQL schema and dashboards.

Everything runs locally from the command line; no server or API is needed. The models learn from `auction.csv`
(10,681 bids in 628 past auctions of three items), so the supported items are exactly:
**Cartier wristwatch**, **Palm Pilot M515 PDA** and **Xbox game console**. Prices are in US dollars.

## Installation
Tested with Python 3.13.18, NumPy 2.5.3, pandas 3.0.5, scikit-learn 1.9.1, SciPy 1.18.1 and joblib 1.6.0. No minimum version is specified. The saved `.joblib` models were written with these scikit-learn and NumPy versions; if loading fails after an upgrade or downgrade, run `python price_advisor.py train` and `python live_forecast.py train` to recreate them.
```bash
pip install -r requirements.txt
```
On Windows use `py -m pip install -r requirements.txt` and `py` instead of `python`. On an older processor, a NumPy error mentioning `X86_V2` is fixed by `pip install "numpy<2.4"`.

`auction.csv` (the past-auction data set everything below learns from) is included in this folder.

## Quick start
```bash
python price_advisor.py train                       # fits the model and saves model.joblib (about 1 minute with evaluation)
python price_advisor.py predict --item "Xbox game console" --days 7 --openbid 9.99
python price_advisor.py items                       # lists the supported items
python live_forecast.py train
python live_forecast.py predict --item "Palm Pilot M515 PDA" --days 7 --openbid 1 --elapsed 5 --high 180 --bids 9
python simulator.py                                 # writes sim_out/*.csv, checks them, compares them with the real data
python test_project.py                              # 60 automatic checks, about 2 minutes
```
`predict` prints JSON: the expected final price, an 80% range, a suggested opening bid and a short tip.

## Project structure
| File | Purpose |
|---|---|
| `price_advisor.py`, `model.joblib` | Price Advisor and its saved model (`model.joblib` is created by `train`) |
| `live_forecast.py`, `live_model.joblib` | Final-price forecast for a running auction |
| `evaluation_protocol.py`, `holdout_auctions.csv`, `dev_protocol.json` | Locked holdout and fixed development splits |
| `dev_baseline_report.csv`, `dev_paired_comparison.csv` | Development evaluation of the Price Advisor |
| `benchmark_price_advisor.py`, `price_advisor_benchmark.csv` | Comparison of model types on all 628 auctions (historical) |
| `price_advisor_report.json`, `live_forecast_report.json` | Saved reports written by `train` |
| `experiments/` | Scripts and result tables of two experiments on the development data (losses/targets; opening-bid floor) |
| `simulator.py`, `sim_ml.py` | Data simulator and the learned models it uses in ML mode |
| `simulator_validation.py`, `sim_out/validation*.csv` | Simulator validation script and its outputs |
| `categories.json` | Optional extra simulator categories with ASSUMED prices |
| `schema.sql`, `queries.sql`, `load_db.sh`, `db/`, `docker-compose.yml` | PostgreSQL schema, 8 dashboard queries, loader and optional Docker/Metabase setup |
| `local_prices_template.csv` | Header for your own price data |
| `test_project.py` | Automatic checks |
| `requirements.txt`, `.gitignore`, `.gitattributes` | Dependencies and repository settings |

## 1. Price Advisor

### How it works
Input: item, auction length in days, opening bid. The prediction is the average, in log space, of two models fitted on log(final price):
1. **Gradient boosting** (depth 1, Huber loss, 150 trees, learning rate 0.05, subsample 0.8);
2. **Ridge regression** (alpha 3) in which every item has its own slopes for duration and opening bid. It also uses the opening bid relative to the item's typical price and a "very low opening bid" flag (at most 1% of the typical price).

The item matters most, then the opening bid; the duration has almost no effect in this data (only 3-, 5- and 7-day auctions).

**80% range.** The expected price plus the 10% and 90% quantiles of the model's out-of-fold errors per item (items with fewer than 30 auctions share one pooled range; errors come from ordinary and from unseen-opening-bid folds).
**Opening-bid protection.** The final price is never below the opening bid (true for all 628 auctions), so the lower end of the range is raised to the opening bid, but never above the upper end. The expected price and the upper end do not change. For a high opening bid the expected price can therefore lie below the lower end of the range. The protection switches itself off if the training data contains a price below its opening bid.
**Suggested opening bid and tip.** In the data, low opening bids attracted about three times more bids without lowering the final price; the advisor suggests about 10% of the expected price. This is observed data, not an experiment.

### Evaluation
Evaluation uses one row per auction. Development results use 502 development auctions (5-fold cross-validation repeated 5 times with fixed splits, `evaluation_protocol.py baseline`); the item's typical price and every range come from the training part of a split only.
- **Ordinary validation:** usual folds.
- **Strict validation:** auctions with the same item and opening bid always stay on the same side of a split, so the model has never seen that opening bid for that item. It is harsher than real use; real use lies in between.

| 502 development auctions | MedAPE | MALE | MAE | RMSE | 80% range coverage |
|---|---|---|---|---|---|
| Ordinary: item median | 10.8% | 0.274 | 135.2 | 387.3 | – |
| Ordinary: previous gradient boosting (depth 2) | 9.9% | 0.240 | 111.1 | 308.3 | – |
| Ordinary: **Price Advisor** | 10.4% | 0.241 | 112.3 | 311.3 | 81.6% |
| Strict: item median | 10.8% | 0.274 | 135.2 | 387.0 | – |
| Strict: previous gradient boosting (depth 2) | 13.6% | 0.274 | 121.0 | 317.7 | – |
| Strict: **Price Advisor** | 11.0% | 0.244 | 114.4 | 299.2 | 81.6% |

MedAPE is the median absolute percentage error; MALE is the mean absolute log error (lower is better for both). Coverage is that of the unclipped range; the opening-bid protection does not change coverage and made the range about 3% narrower on average.
On familiar opening bids the Price Advisor is not more accurate than the depth-2 model; its advantage is robustness on opening bids it has not seen, and that advantage is suggestive, not established (the corrected confidence range in `dev_paired_comparison.csv` includes zero). The gain over the item median is clear on Cartier and small on Palm Pilot and Xbox. These numbers are from a small sample of 502 auctions.

### Locked holdout
126 of the 628 auctions (20%) are reserved as a holdout and listed in `holdout_auctions.csv`. The split is stratified by item and price tier and chosen by a fixed hash, so it never changes. `dev_protocol.json` stores a fingerprint of the development splits. The holdout is not used for training, tuning, simulator calibration or routine tests, and its evaluation (`python evaluation_protocol.py final --confirm`) is meant to be run once, at the very end; the guard against running it twice is a convenience, not proof. `model.joblib` produced by `python price_advisor.py train` is fitted on all 628 auctions, so it is not the model that a holdout evaluation would score.

### Limits
- 628 auctions, 3 items, one old US marketplace. Nothing is validated for other items, countries or current prices; retrain on your own data before relying on the numbers.
- Cartier (price spread 200 to 1,850) causes most of the money error; its median error is about 50%.
- Ranges are well calibrated on familiar opening bids and somewhat too narrow on unseen ones. Cartier ranges are wide.
- The opening bid is a hint about value (sellers of valuable items start higher), not a cause of the price.

### Using your own data
One row per auction, one currency per item (`n_bids` is optional; see `local_prices_template.csv`):
```
item,duration_days,openbid,price,n_bids
```
```bash
python price_advisor.py train --data auction.csv my_prices.csv
python price_advisor.py items
```
Excel-style CSV files work (`;` separator, decimal comma, BOM). Items with fewer than 10 rows are dropped with a warning.

### Other commands
```bash
python evaluation_protocol.py baseline     # development-only evaluation: rewrites dev_baseline_report.csv and dev_paired_comparison.csv
python benchmark_price_advisor.py          # model comparison on all 628 auctions (3-6 minutes)
python experiments/experiment1.py          # experiment scripts (development data only; run from this folder)
```

## 2. Live forecast
`live_forecast.py` predicts the final price of a running auction from the highest bid so far, the number of bids and the time elapsed. Median error of the final-price guess (`live_forecast_report.json`; cross-validated on all 628 auctions, so these figures are historical):

| Time passed | Guess = current high bid | Guess = item median | Live forecast |
|---|---|---|---|
| 10% | 59.3% | 11.0% | 10.7% |
| 25% | 51.0% | 11.0% | 9.8% |
| 50% | 36.1% | 11.0% | 9.1% |
| 75% | 23.9% | 11.0% | 8.7% |
| 90% | 13.9% | 11.0% | 7.9% |
| 97% | 5.4% | 11.0% | 5.4% |

It helps most in the middle of an auction; near the end the current bid is already the best guess and is used automatically. It needs bid-level data.

## 3. Data simulator
`simulator.py` learns from the real data (item and length mix, opening bids, price spread, bid counts, when bids arrive, how concentrated bidders are) and writes fake `users.csv`, `listings.csv`, `bids.csv` (matching `schema.sql`) and `validation.csv`. Fake users are called `user_000001`, ...; no real bidder names are copied. About 19% of the listings are still running at "now".

```bash
python simulator.py                                              # ML mode, 2000 listings over the last 30 days
python simulator.py --mode stats                                 # statistics only, no scikit-learn
python simulator.py --listings 5000 --days 60 --seed 7 --now 2026-12-01 --out sim_out
python simulator.py --categories categories.json                 # add extra categories with ASSUMED prices
python simulator.py --data my_auctions.csv                       # learn from another file in the auction.csv format
```
Options: `--mode`, `--listings`, `--days`, `--users` (at least 100), `--seed`, `--now`, `--out`, `--categories`, `--real-share`, `--data`. Invalid values stop with a clear message.

### Modes
- **ML mode (`--mode ml`, default).** Three models from `sim_ml.py`: the Price Advisor's model plus a real past error gives the final price; gradient boosting with Poisson loss and a negative-binomial spread gives the number of bids; gradient-boosting quantile models give how fast the highest bid climbs (each auction gets its own speed). Length and opening bid are drawn together from a real auction, because short auctions start much higher (3-day median opening bid 99, 7-day 9.99). Takes about 15 seconds longer to start.
- **Stats mode (`--mode stats`).** Statistics and random sampling only. Prices climb too slowly during an auction, so do not use it for charts of price over time.

### Bidders and bids
- **Bidders.** A pool of fake users is sized from the real mean bids per bidder (`USER_POOL_FACTOR = 3.0`); each user's activity follows the real bids-per-bidder distribution raised to `ACTIVITY_POWER = 1.5`, so a few users bid a lot. For each auction the number of different bidders is the number of bids times a bidders-per-bid ratio taken from a random real auction, at least 2 when there are 2 or more bids. About one in eight users also sells; sellers never bid on their own listings; nobody outbids themselves twice in a row.
- **Bid times.** Sampled from the real distribution of bid times for that auction length, so about half of the bids fall in the last day.
- **Bid amounts.** Always rise within an auction, from the opening bid to the final price along the learned (ML) or statistical (stats) price path. Each bid beats the previous one by at least the **minimum increment**, which grows with the price (0.05 below $1, 0.25 below $5, 0.50 below $25, 1 below $100, 2.50 below $250, 5 below $500, 10 below $1,000, 25 below $2,500, 50 below $5,000, then 100).
- **Whole-dollar rounding.** In the real development bids, 79.5% of bids of $1 or more are whole dollars (68%, 84%, 76% and 91% for bids under $10, $10-100, $100-500 and over $500). The simulator rounds a bid to a whole dollar with the real frequency of its amount group, estimated from the data it learns from. Rounding uses its own random stream (`[seed, 1]`), so it never changes any other random choice. A rounded bid is never below the opening bid or below the previous bid plus the minimum increment (if rounding would break that, it is rounded up to the next whole dollar). Bids under $1 are never rounded.
- **Opening-bid protection.** No bid is ever below its listing's opening bid; this is one of the integrity checks.

### Reproducibility
The same `--seed`, `--now` and data give byte-identical files (checked in the tests and by `simulator_validation.py`). A different `--now` shifts all timestamps and changes which listings are still running, so use the same `--now` when comparing runs.

### Integrity checks
Eleven checks run every time and the run stops if one fails: unique ids, every bidder and seller exists, bids rise within each auction, bids lie inside the auction window and not in the future, sellers never bid on their own listing, nobody outbids themselves in a row, `n_bids` matches the bid rows, no bid is below the start price, closed auctions end in the past with final price = highest bid and winner = last bidder, active auctions end in the future with no final price, and current price = highest bid so far.

### Validation against real data
```bash
python simulator_validation.py
```
runs both modes with seeds 1, 2 and 3 (2000 listings each, `--now 2026-12-01`) on the **502 development auctions only** and checks that the same seed gives identical files. It writes `sim_out/validation.csv` (ML mode, seed 1), `sim_out/validation_stats.csv` (stats mode, seed 1) and `sim_out/validation_seeds.csv` (mean and spread over the 3 seeds, both modes, with extra bidder and whole-dollar metrics). Mean over 3 seeds:

| Metric | Real (development) | ML mode | Stats mode |
|---|---|---|---|
| Highest bid / final price at 25% / 50% / 75% / 90% of the time | 0.49 / 0.63 / 0.77 / 0.86 | 0.57 / 0.66 / 0.73 / 0.81 | 0.15 / 0.24 / 0.36 / 0.50 |
| Median opening bid, 3-day / 7-day auctions | 99 / 9.99 | 99 / 9.99 | 9.99 / 9.99 |
| Median final price: Cartier / Palm Pilot / Xbox | 500 / 232 / 122.5 | 549 / 236 / 130 | 540 / 226 / 120 |
| Mean bids per auction | 16.9 | 16.6 | 17.6 |
| Share of bids in the last day / last hour | 49.9% / 15.9% | 50.4% / 15.9% | 50.9% / 16.4% |
| Median bids if opening bid < 25% / > 60% of typical | 22 / 6 | 21 / 6 | 21 / 7 |
| Whole-dollar bids (of $1 or more) | 79.5% | 83.0% | 81.3% |
| Different bidders per auction (mean) | 8.2 | 9.4 | 10.0 |
| Different bidders in auctions with 41+ bids | 14.7 | 25.9 | 23.8 |
| Bids per bidder / bidders who bid only once | 2.99 / 43.1% | 3.20 / 34.8% | 3.23 / 35.1% |
| Share of bids from the top 10% of bidders | 36.7% | 34.2% | 34.6% |

### Simulator limitations
- Behaviour is learned from 3 old US items; extra categories borrow it and use ASSUMED prices (`categories.json`, marked `price_basis = 'assumed'`), which are placeholders, not measurements.
- Auctions with many bids get too many different bidders (about 26 against 15 real in ML mode for 41+ bids), and bidders are somewhat less concentrated than in the real data (35% of bidders bid only once against 43% real; the top 10% of bidders place 34% of the bids against 37% real).
- ML-mode final prices run about 10% (Cartier) and 6% (Xbox) above the real medians; the real Cartier median is itself uncertain (136 auctions). Rounding adds about 0.5% to ML final prices on average.
- Early in an auction the ML-mode highest bid is higher than in the real data (0.57 against 0.49 at 25% of the time).
- Bid and listing ids are assigned listing by listing, not in time order. Real proxy-bidding noise (bids that do not rise) is not modelled. Users only bid and sell: no messages, favorites or views.
- ML mode needs about 15 seconds to train and about 2 minutes for 20,000 listings. Unless `--data` points to a development-only file, `simulator.py` learns from every auction in the file it is given; `simulator_validation.py` always uses development auctions only.

## 4. Database and dashboards
```bash
python simulator.py
./load_db.sh "postgresql://USER:PASSWORD@localhost:5432/DBNAME"      # needs psql; creates tables and loads sim_out
psql "postgresql://USER:PASSWORD@localhost:5432/DBNAME" -f queries.sql
```
Or with Docker: `docker compose up -d`, then open http://localhost:3000 (Metabase) and add PostgreSQL (host `db`, database/user/password `bidnow`, a throwaway local database) and paste queries from `queries.sql`. `schema.sql` is a draft to agree on with the Core team.
`schema.sql`, `load_db.sh` and the 8 queries were run on PostgreSQL 18.4 with simulator output; `docker-compose.yml` and Metabase were not tested.

## 5. Tests
```bash
python test_project.py
```
60 checks (about 2 minutes): input handling, Price Advisor quality and range behaviour, opening-bid protection, live forecast, evaluation-protocol guards, simulator integrity, same-seed reproducibility, bidder-set validity, whole-dollar rounding (share, minimum increment, opening bid, price effect) and model quality guards. Tests fit and evaluate on the 502 development auctions only; they never score the holdout and never create `holdout_result.json`. The tests retrain with `--no-eval`, which rewrites the saved models and reports, and restore the originals afterwards.
