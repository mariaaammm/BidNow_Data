# Market research notebook (EDA)

`eda.ipynb` analyses the Kaggle [Online Auctions dataset](https://www.kaggle.com/datasets/onlineauctions/online-auctions-dataset): 10,681 bids in 628 eBay auctions of 3 items. The question is how an auction on BidNow could work best: which opening bid, how long and how bidders behave.

## Run it

From the project root, with the virtual environment active:

```bash
pip install -r requirements.txt
pip install missingno scipy        # if they are missing
jupyter notebook notebooks/eda.ipynb
```

Open the notebook from the `notebooks/` folder and choose **Run All**. It reads `../data/auction.csv`, so the path only works from this folder. It takes about a minute. The saved outputs are stored in the file, so you can also read it on GitHub without running it.

## What is inside

| Section | What it answers |
|---|---|
| Data checks (missing values, unique values, duplicates, consistency, logic checks) | Is the data clean? What is one row? |
| Building the auction-level table | One row per auction, so each auction counts once |
| Market overview, Outliers | The 3 items, auction types, price levels, extreme values |
| Opening bid, Low and high starts | Does a low start bring more bidders or a lower price? |
| Auction length | Do longer auctions end higher? |
| Bid timing | When are the bids placed? When is the winning bid placed? |
| Competition | How many bidders and bids per auction and what do they do to the price? |
| Final price, All together | What is linked to the final price when everything is compared |
| Bidder behaviour | Bids per bidder, one-time bidders, does a bidder rating or experience help? |
| Summary | Findings, advice for BidNow and what is still missing |

## Main findings

- The data is stored per bid. Market questions use the auction-level table.
- Compare prices only inside one item. The 3 items have very different price levels.
- A low opening bid brings more bidders and does not lower the final price.
- Bids come late: 50.3% of all bids are placed in the last day and the winning bid is placed in the last hour in 65.4% of the auctions. The advice for BidNow is to think about extending an auction after a late bid.
- 42.8% of the bidders bid only once. The rating of a bidder does not help to predict the price.
- Sellers choose the opening bid and the auction length themselves, so the results show links and not causes.

## Limits

- Old US eBay data in dollars for only 3 products. Use the behaviour (timing, effect of the opening bid) and not the prices.
- No statistical tests and no price model yet. These are the next steps (see the end of the notebook).

## Files

```
notebooks/
├── eda.ipynb
└── README.md
data/
└── auction.csv
```