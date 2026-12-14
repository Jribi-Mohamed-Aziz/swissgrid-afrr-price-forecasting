# Data

The dataset is **not** stored in this repository (instruction of our lab supervisor). Download it here:

**https://www.swisstransfer.com/dl/01a1bcee-7945-709b-89e8-ecd4834fe3f2**

> SwissTransfer links expire after a limited time. If the link no longer works, ask the project team or the
> lab supervisor for a fresh copy of the Swissgrid offers dataset.

## Where to put it

Extract the archive so that the `offers/` folder sits directly in this `data/` folder:

```
data/
├── README.md                      (this file, the only tracked file in data/)
└── offers/
    ├── auction_type=aFRR/
    │   ├── year=2019/data.parquet
    │   ├── ...
    │   └── year=2027/data.parquet
    └── auction_type=mFRR/          (present in the archive, not used by this project)
        └── ...
```

If the archive extracts to a different folder name (for example a wrapper folder around `offers/`), move the
`offers/` folder so the layout above holds. Quick check from the repository root:

```bash
python -c "from src.data_processing import load_offers; print(load_offers('data/offers').shape)"
```

It should print `(26003, 21)` for the snapshot used in our report (26,003 aFRR bid rows).

If you keep the data elsewhere, every command accepts `--offers <path-to-offers>` and every config has an
`offers_path` entry; paths are relative to the repository root.

## What the files contain

One Parquet row per **bid**, Hive-partitioned by `auction_type` and `year`. The columns we use:

| Column | Meaning |
|---|---|
| `auction_id` | identifies one auction (one direction, one product) |
| `auction_frequency` | `daily` (4-hour blocks), `weekly`, or `weekly_anticipated` (excluded) |
| `direction` | `upwards` / `downwards` |
| `time_block` | daily block such as `08_12`; empty for weekly auctions |
| `date` | delivery date (Monday of the delivery week for weekly auctions) |
| `gate_closure_time_utc` | when bids close; results are assumed public 2 hours later |
| `power_price`, `awarded_volume` | price (CHF/MW for the whole delivery period) and accepted MW of the bid |
| `accepted`, `is_anticipated`, `day_type`, `holiday_share` | flags and calendar information |

Only accepted aFRR bids are published (no rejected bids, no supplier identity). The marginal price of an auction
is the highest accepted price; it is computed by `src/data_processing.py`.

## Generated data

Everything the pipelines derive from these files (auction targets, predictions, decision logs) is written to
`results/` as Parquet and is ignored by Git as well; only small summary tables (CSV/JSON) are versioned.
