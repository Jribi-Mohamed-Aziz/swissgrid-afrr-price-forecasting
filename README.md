# Forecasting and bidding in Swissgrid's aFRR capacity auctions

EPFL CS-433 (Machine Learning) · ML4Science project · Aicha Abouda, Eya Jmaia, Mohamed Aziz Jribi

Swissgrid buys **aFRR** (automatic frequency restoration reserve, called *SRL* in Switzerland) through auctions:
suppliers promise to raise or lower their power output on request, and get paid for keeping that capacity
available. Every auction is sealed-bid and **pay-as-bid**: Swissgrid accepts offers from the cheapest upwards until
its need is covered, and each accepted offer is paid its own price. The price of the last accepted offer is the
**marginal price**.

We asked two questions:

1. **Can we forecast the marginal price of an auction before it closes**, better than simply repeating the last
   published price?
2. **Can that help a supplier earn more?** If you had to choose a bid price at every auction, how should you do it,
   and does a reinforcement-learning agent beat a simple rule?

The project goes step by step, each step reusing the previous one:

| Step | What we did | Where |
|---|---|---|
| 1. Data analysis | how prices are formed, what is known before an auction | `src/analysis.py`, `notebooks/01_data_analysis.ipynb` |
| 2. Baseline | persistence: the last published price of the same series | `src/baseline.py`, `notebooks/02_baseline.ipynb` |
| 3. Supervised models | quantile forecasts (linear, random forest, gradient boosting) that correct the baseline | `src/forecasting.py`, `notebooks/03_supervised_models.ipynb` |
| 4. Reinforcement learning | a bidding agent in a market simulator, compared with simple rules and with forecast-based bids | `src/bidding/`, `src/forecast_bidding.py`, `notebooks/04_reinforcement_learning.ipynb` |

One rule holds everywhere and is checked by tests: **an auction's result may only be used two hours after its gate
closure**. Every feature, forecast and learning update only sees results that were already public at that time.

---

## Contents

- [Dataset](#dataset)
- [Installation](#installation)
- [Project structure](#project-structure)
- [Reproducing the results](#reproducing-the-results)
- [Method](#method)
  - [Data analysis and preprocessing](#1-data-analysis-and-preprocessing)
  - [Baseline](#2-baseline)
  - [Supervised models](#3-supervised-models)
  - [Reinforcement learning](#4-reinforcement-learning)
- [Evaluation](#evaluation)
- [Main results](#main-results)
- [Limitations](#limitations)
- [Conclusions](#conclusions)

---

## Dataset

The data are the bids published by Swissgrid for the aFRR auctions, January 2019 to November 2026: 26,003 bid rows,
of which 22,518 belong to 5,643 regular daily and weekly auctions (anticipated auctions, settled a year ahead, are
excluded). Only **accepted** offers are published, with their price (CHF/MW for the whole delivery period) and volume;
rejected offers and supplier identities are not.

**The dataset is not in this repository** (our lab supervisor asked us not to version it). Download it from:

**https://www.swisstransfer.com/dl/01a1bcee-7945-709b-89e8-ecd4834fe3f2**

> ⚠️ SwissTransfer links expire after a limited time. If the link is dead, contact the team or the lab supervisor
> for a copy. This is the main reproducibility risk of the project: the code and configurations are versioned, the
> data are not.

**Setup.** Extract the archive so that the `offers/` folder ends up inside `data/`:

```
data/offers/auction_type=aFRR/year=2019/data.parquet
data/offers/auction_type=aFRR/year=2020/data.parquet
...
```

(the archive also contains `auction_type=mFRR/`, which we do not use). Check it from the repository root:

```bash
python -c "from src.data_processing import load_offers; print(load_offers('data/offers').shape)"
# (26003, 21)
```

All paths are relative to the repository root. If you keep the data somewhere else, pass `--offers <path>` to the
commands below or edit `offers_path` in the configs. See [`data/README.md`](data/README.md) for the columns.

Git ignores everything in `data/` except its README, and every Parquet file anywhere in the repository (the pipelines
write auction-level tables derived from the data as Parquet). Only small summary tables (CSV/JSON) of the results are
versioned.

## Installation

Python 3.10 or newer (we used 3.14 on Windows).

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate        macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python -m pytest -q        # 84 tests on synthetic data, under a minute; no dataset needed
```

The dependencies are deliberately few: numpy, pandas, pyarrow, scikit-learn, matplotlib, pytest and the Jupyter
packages needed to run the notebooks.

## Project structure

```
.
├── README.md
├── requirements.txt
├── pytest.ini
├── configs/                         one JSON file per experiment
│   ├── supervised_weekly.json       supervised study on weekly auctions 2019-2025 (main, TA feedback)
│   ├── supervised_daily.json        supervised study of the original presentation (daily test 2026)
│   ├── supervised_gbm_bidding.json  gradient-boosting forecasts used by the forecast-based bidding rule
│   ├── rl_daily.json                RL study on daily auctions
│   └── rl_weekly.json               RL study on weekly auctions (test year 2025)
├── data/
│   └── README.md                    download and setup instructions (the data themselves are not versioned)
├── notebooks/                       the report, in reading order (they read results/, they do not write)
│   ├── 01_data_analysis.ipynb
│   ├── 02_baseline.ipynb
│   ├── 03_supervised_models.ipynb
│   └── 04_reinforcement_learning.ipynb
├── src/
│   ├── data_processing.py           load, validate, one marginal price per auction
│   ├── analysis.py                  exploratory data analysis tables
│   ├── baseline.py                  persistence baseline
│   ├── evaluation.py                test selection, leakage audit, log-price metrics
│   ├── pipeline.py                  runs the baseline end to end
│   ├── forecasting.py               supervised quantile models, walk-forward, overfitting study
│   ├── forecast_bidding.py          bids derived from the forecasts, compared with the RL agent
│   ├── plotting.py                  shared figure style
│   └── bidding/                     market simulator and RL
│       ├── market.py                auction books, acceptance rule, revenue
│       ├── features.py              leak-free features (shared with the supervised models)
│       ├── environment.py           replay environment, capacity, delayed outcomes
│       ├── policies.py              fixed rules and the linear Q-learning agent
│       └── experiment.py            train / validation / test protocol for the agent
├── tests/                           pytest suite (synthetic data only)
├── results/                         outputs of the commands below, one folder per experiment
└── scratch/                         local archive, ignored by Git (see below)
```

`scratch/` holds everything that is not part of the submission but that we did not want to delete: the teammates'
original working folders, the French notebooks, documents and presentations, the notebook generator scripts, earlier
result folders and earlier RL variants. It is listed in `.gitignore`, so it stays on the machine where it was created.

## Reproducing the results

Run from the repository root, in this order (each command refuses to overwrite an existing output folder, so delete
or rename it first if you rerun). Times are rough, measured on a 22-thread laptop with the runs in parallel.

```bash
# 2. Baseline (≈ 1 min)
python -m src.pipeline --offers data/offers --output-dir results/baseline

# 3. Supervised models
python -m src.forecasting --config configs/supervised_weekly.json      --output-dir results/supervised/weekly       # ≈ 10 min
python -m src.forecasting --config configs/supervised_daily.json       --output-dir results/supervised/daily        # ≈ 15 min
python -m src.forecasting --config configs/supervised_gbm_bidding.json --output-dir results/supervised/gbm_bidding  # ≈ 10 min

# 4. Reinforcement learning (≈ 20-40 min each), then the forecast-based bidding rule (≈ 2 min)
python -m src.bidding.experiment --config configs/rl_daily.json  --output-dir results/rl/daily
python -m src.bidding.experiment --config configs/rl_weekly.json --output-dir results/rl/weekly
python -m src.forecast_bidding --rl-config configs/rl_daily.json \
    --forecast results/supervised/gbm_bidding/predictions_all_models.parquet \
    --rl-decisions results/rl/daily/test_decisions.parquet --output-dir results/rl/forecast_bidding
```

The five long commands are independent and can run in parallel (the last one needs `gbm_bidding` and `rl/daily`).
Everything is seeded: rerunning gives the same numbers (we checked that the RL and gradient-boosting results are
identical to the files produced before the reorganisation).

Then open the notebooks (VS Code or Jupyter, with the project environment as kernel) and run them in order, or run
them headless. On a fresh clone, notebooks 01 and 02 only need the data, but **03 and 04 need the commands above to
have run first**: they read the per-auction Parquet tables (`predictions_all_models.parquet`, `test_decisions.parquet`)
that the experiments write and that Git does not version.

```bash
jupyter nbconvert --to notebook --execute --inplace notebooks/01_data_analysis.ipynb   # same for 02, 03, 04
```

Each experiment folder contains a `report.json` (configuration, periods, chosen settings, git commit), the summary
tables as CSV, and the detailed per-auction tables as Parquet (not versioned).

## Method

### 1. Data analysis and preprocessing

**Preprocessing** (`src/data_processing.py`). Each Parquet row is a bid. We keep aFRR, drop anticipated auctions,
check that every bid of an auction agrees on its metadata (direction, frequency, block, dates), reject missing or
invalid prices and unknown units, convert gate closures to UTC, and compute **one target per auction: the highest
accepted price** (the marginal price). Nothing is silently dropped or imputed: inconsistent data stop the pipeline
with an explicit error. Each auction gets `available_at = gate closure + 2 h`, the moment its result is assumed public.

**What the data told us** (`notebooks/01_data_analysis.ipynb`):

- The two frequencies are very different markets. A weekly auction accepts a median of 11–15 offers for about 380 MW;
  a daily 4-hour block accepts **2 offers** for 40–47 MW, and 37 % of the daily upward auctions accept a single offer.
  One supplier changing its price can move the daily price a lot.
- Prices are **very persistent**: the rank correlation between consecutive prices of the same series is 0.91–0.96.
  This is the motivation for the baseline.
- The **level changes a lot from year to year** (2022 was five to ten times more expensive than 2026), more than from
  month to month. Hence the supervised models predict a deviation from the last price, not a level.
- The price depends strongly on the **time block**, especially downwards (the 12–16 h block costs about ten times the
  evening blocks, plausibly because of solar production).
- The **order book** of the last auction matters: when the marginal price was set by an isolated offer (less than
  10 % of the volume near it), the next daily price is 20 % lower in median, against 3 % when the price was well
  supported. This became the most useful feature family.
- Upward and downward prices are related (rank correlation 0.53 daily, 0.73 weekly) but not interchangeable; some
  correlations even change sign across years, so we only trust information that helps out-of-sample.

**Features** (`src/bidding/features.py`, shared by the supervised models and the RL agent). For every auction,
features are computed only from results published by its gate closure, with an as-of join on `available_at`:

| Family | Count | Content |
|---|---|---|
| price | 9 | level of the last price, distance to the mean of the last 7 / 30 auctions, volatility, trend, age of the information, length of history |
| book | 4 | dispersion, share of volume near the marginal price, volume and number of offers of the last auction |
| calendar | 16 | direction, frequency, time block, day type, holidays, day of week and month (cyclical) |
| cross | 3 | last price of the other direction, weekly price per block, mean of the last sitting |
| weekly | 2 | for weekly auctions: recent daily prices compared with the weekly price |

### 2. Baseline

**Persistence** (`src/baseline.py`): the forecast of an auction is the latest marginal price of the **same series**
(same direction, frequency and time block) that was published before its gate closure. A series without history (the
twelve daily series on their first day) gets no forecast and is reported as missing rather than filled.
`src/evaluation.py` independently audits every forecast: reference from the same series, published in time, never the
auction itself, price copied exactly. Test period: deliveries from January 2025 to the end of the data.

### 3. Supervised models

**Target.** All models predict $y = \log_{10}(\text{price}) - \log_{10}(\text{last published price})$. Predicting 0
gives back the baseline, so a model only learns a *correction*; working with ratios makes a 2019 weekly price of
2,000 CHF/MW and a 2026 daily block at 5 CHF/MW comparable, and lets one model learn from every series.

**Quantiles.** Each model gives the 10th, 50th and 90th percentiles; p50 is the point forecast and p10–p90 should
contain the price 80 % of the time. They are learned with the pinball (quantile) loss.

**Models** (`src/forecasting.py`), all on the same features and target:

- **Linear quantile regression** with an L1 penalty, on standardised features (statistics of the training rows only).
- **Quantile random forest** (Meinshausen, 2006), implemented on top of scikit-learn: the quantiles are those of the
  training targets that share leaves with the new auction, so the three quantiles never cross.
- **Gradient boosting** (`HistGradientBoostingRegressor`, quantile loss), one model per quantile.

**Protocol: monthly walk-forward.** Before each month, every model is refit on all auctions whose results were
published before the first gate closure of that month, then frozen for the month. Hyper-parameters are chosen with
the same walk-forward on validation months only (lowest mean pinball loss; one-standard-error rule for the forest),
then frozen for the test. We run two studies:

| Study | Data | Validation | Test |
|---|---|---|---|
| **Weekly** (main, TA feedback) | weekly auctions, deliveries 2019–2025 only | 2024 (106 auctions) | 2025 (104 auctions) |
| **Daily** (original presentation) | all auctions since 2019 | Oct 2025 → Mar 2026 (2,236, mostly daily) | Apr → Nov 2026 (2,729, mostly daily) |

The daily study validates on daily auctions on purpose: the daily market only exists since 30 September 2025, and
tuning on older (weekly-only) data would tune for another problem. A third run (`supervised_gbm_bidding`) produces
out-of-sample gradient-boosting forecasts from January 2025 on, used by the forecast-based bidding rule of step 4.

### 4. Reinforcement learning

**Simulator** (`src/bidding/market.py`, `environment.py`). We cannot test a strategy on the real market, so we replay
every historical auction with **one extra 5 MW offer, ours**. Swissgrid's demand is the historical accepted volume;
our offer is ranked by price among the accepted ones and served cheapest first, so it is accepted if it fits under
the demand and displaces the most expensive historical MW otherwise. Revenue is pay-as-bid: our price × accepted MW.
The historical book is never modified, i.e. **competitors do not react to us**: this is the main assumption.

**The RL problem.** One step = one auction, in gate-closure order. The **action** is a markup *m* among 15 values
(0.5 … 2), and the bid is *m* × the last published price of the series (*m* = 1 is the persistence forecast). The
**reward** is the revenue, normalised by reference price × MW so that cheap and expensive auctions weigh the same.
Because our bids do not change future auctions in this replay, the problem is a **contextual bandit** (γ = 0).

**Agent** (`src/bidding/policies.py`). A linear Q-function per markup on standardised features, ε-greedy exploration
(ε from 0.30 to 0.02 during training, 0 at test), stochastic gradient updates that only use outcomes **after they are
published**, several passes over the training period, 5 seeds (we report the mean, never the best seed).

**Protocol** (`src/bidding/experiment.py`). Chronological train / validation / test. On validation we choose the agent's
feature families, learning rate, reward weighting and number of passes, and the best **fixed markup**, the simple
rule the agent must beat. The agent is then retrained on train + validation, frozen, and evaluated once on the test,
next to "bid the last price" and a hindsight oracle (an upper bound). Differences are tested with a paired block
bootstrap over weeks; a sensitivity analysis replays the frozen policies with other acceptance rules and bid sizes.

| Study | Train | Validation | Test |
|---|---|---|---|
| Daily | Oct 2025 → Mar 2026 (2,184 auctions) | Apr → Jun 2026 (1,091) | 1 Jul → 10 Nov 2026 (1,574) |
| Weekly | 2019 → 2023 (482) | 2024 (106) | 2025 (104) |

**Forecast-based bidding** (`src/forecast_bidding.py`) links steps 3 and 4: on the same daily test, bid
*m* × (p50 or p10 forecast), with *m* chosen on validation, and compare with the RL agent.

## Evaluation

- **Chronological splits only**, never random; the test is used once, after every choice is frozen.
- **No look-ahead**: the two-hour publication rule for features, references, training rows and RL updates (unit
  tests check that removing all future data does not change a forecast, and that the 12 daily auctions closing
  together never see each other).
- **Forecast metrics** on the log10 price: MAE and RMSE of p50, p10–p90 coverage, mean pinball loss, share of
  over-forecasts. They are reported per frequency × direction because daily auctions vastly outnumber weekly ones.
  A log10 MAE of 0.1 means a typical error factor of 10^0.1 ≈ 1.26.
- **Bidding metrics**: simulated revenue over the test, acceptance rate, share of the oracle bound.
- **Uncertainty**: paired block bootstrap over delivery weeks (5,000 resamples) for every comparison, since auctions
  in the same week share market conditions.

## Main results

All numbers are on test periods that were not used for any choice. Log10 MAE of the p50 forecast (lower is better;
in brackets the typical error factor).

**Supervised, weekly study** (test: the 104 weekly auctions of 2025, `results/supervised/weekly`):

| | Baseline | Linear | Random forest | Gradient boosting |
|---|---|---|---|---|
| Weekly · upwards (52) | 0.072 (18 %) | 0.065 | 0.064 | 0.064 |
| Weekly · downwards (52) | 0.103 (27 %) | 0.089 | 0.093 | 0.092 |
| **All (104)** | **0.087 (22 %)** | **0.077 (19 %)** | **0.078 (20 %)** | **0.078 (20 %)** |
| p10–p90 coverage (target 80 %) | 73 % ¹ | 77 % | 82 % | 74 % |
| Forecasts too high | 75 % | 65 % | 63 % | 58 % |

¹ Empirical quantiles of the past errors of the baseline, used as a quantile baseline.

All three models beat the baseline (bootstrap 95 % intervals of the MAE difference entirely below zero, for example
linear − baseline = −0.0098 [−0.0154; −0.0042]); the differences between the three models are not significant.

**Supervised, daily study** (test: April → November 2026, 2,729 auctions, `results/supervised/daily`):

| | Baseline | Linear | Random forest | Gradient boosting |
|---|---|---|---|---|
| Daily · upwards (1,335) | 0.099 | 0.094 | 0.093 | 0.093 |
| Daily · downwards (1,330) | 0.129 | 0.123 | 0.121 | 0.121 |
| Weekly · upwards (32) | 0.075 | 0.070 | 0.071 | 0.067 |
| Weekly · downwards (32) | 0.067 | 0.064 | 0.062 | 0.064 |
| **All (2,729)** | **0.113 (30 %)** | **0.108 (28 %)** | **0.106 (27.5 %)** | **0.106 (27.5 %)** |
| p10–p90 coverage | 80 % | 79 % | 84 % | 78 % |
| Forecasts too high | 63 % | 50 % | 49 % | 50 % |

Again all three models beat the baseline in every group with intervals excluding zero; forest and gradient boosting are
tied, the linear model is slightly behind on the pinball loss. These numbers reproduce the original supervised
presentation (the forest there was the unregularised one: 0.1051 overall, against 0.1057 now).

**Bidding, daily test** (1 July → 10 November 2026, 1,574 auctions, one 5 MW bid per auction, `results/rl/daily` and
`results/rl/forecast_bidding`):

| Strategy | Simulated revenue (CHF) | Accepted bids |
|---|---|---|
| Hindsight oracle (upper bound) | 218,842 | 100 % |
| 0.95 × p10 forecast | 115,697 | 91 % |
| 0.85 × p50 forecast | 112,952 | 86 % |
| Fixed markup 0.70 × last price (tuned on validation) | 107,338 | 92 % |
| **RL agent** (mean of 5 seeds) | **107,317** | 90 % |
| Bid the p50 forecast as is | 80,496 | 50 % |
| Bid the last price (persistence) | 54,424 | 38 % |

**Bidding, weekly test** (the 104 weekly auctions of 2025, `results/rl/weekly`): RL agent 539,648 CHF (seeds from
473,710 to 585,927), fixed markup 0.80: 529,163, last price: 246,077, oracle: 861,730.

What is and is not established (paired weekly bootstrap, 95 % intervals):

- Bidding below the last price instead of at it **doubles** the revenue: +52,914 CHF daily [+37,398; +69,670] and
  +283,087 CHF weekly [+162,432; +436,513].
- The RL agent is **not** distinguishable from the tuned fixed markup: −20 CHF daily [−1,426; +1,000], +10,484 CHF
  weekly [−88,468; +115,172].
- Bidding 0.85 × the supervised p50 forecast beats the RL agent by +5,634 CHF [+2,968; +8,277] on the daily test.

## Limitations

- **Exogenous market.** The simulator assumes competitors would not react to our bids. If a supplier always bid 30 %
  below the last price, others would adapt. All revenues are simulated and are revenues, not profits (no costs).
- **Accepted offers only.** Without rejected offers we do not see the full supply curve, and demand is assumed equal to
  the historical accepted volume.
- **Little data where it matters.** The daily market has 13 months of history (an 8-month supervised test and a
  4.3-month RL test); the weekly studies have a full test year but only 104 test auctions. Weekly conclusions in
  particular come with wide confidence intervals.
- **No external information.** No day-ahead electricity prices, hydrology or demand forecasts; the largest errors are
  sudden jumps that the published auction data cannot anticipate.
- **Quantile calibration** is imperfect (coverage between about 70 % and 85 % instead of 80 % depending on the model
  and study).
- **Dataset availability.** The SwissTransfer link expires; without the data, only the tests (synthetic data) can be run.

## Conclusions

- **The marginal price is predictable, but only a little better than "same as last time".** Prices are very
  persistent; all three supervised models beat the baseline in both studies, with errors going from about 22 % to 20 %
  (weekly 2025) and from 30 % to 27.5 % (daily 2026). The gain is small but robust.
- **Most of the gain comes from the problem formulation, not the algorithm.** Predicting the deviation from the last
  price with leak-free features (especially the shape of the last order book) matters more than the model: linear,
  forest and boosting are statistically tied.
- **The baseline is biased upwards** (it is too high in 63–75 % of test auctions, because spikes revert); the models
  remove this bias, which matters for a supplier since an over-priced bid is rejected.
- **For bidding, the decision rule matters more than the forecast's last decimals.** Bidding 20–30 % below the last
  price doubles the simulated revenue. Our RL agent learns this by itself, but it does not beat a fixed markup tuned
  on validation; combining the supervised forecast with a simple markup does better than the agent.
- **Regularising the random forest** (TA feedback) reduced its train–test gap without changing its test accuracy.

Natural next steps would be to give the forecast quantiles to the RL agent, to model capacity shared between weekly
and daily auctions (a truly sequential problem with γ > 0), and to simulate competitors that react to our bids.

**Who did what.** Eya Jmaia: data analysis. Aicha Abouda: supervised models. Mohamed Aziz Jribi: reinforcement
learning. The data processing, baseline and evaluation code were written together.
