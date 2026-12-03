"""Build the Presentation notebook. Run from the repository root."""
from pathlib import Path
import json
import textwrap

cells = []


def md(source):
    cells.append({"cell_type": "markdown", "metadata": {},
                  "source": textwrap.dedent(source).strip()})


def code(source):
    cells.append({"cell_type": "code", "metadata": {}, "execution_count": None,
                  "outputs": [], "source": textwrap.dedent(source).strip()})


md(r"""
# Forecasting Swissgrid aFRR marginal prices
### Data understanding and Baseline A · CS-433 ML4Science

**Progress presentation · 3 December 2026**

**Research question:** Before an auction closes, how well can we forecast its highest accepted capacity bid price?

We have implemented data validation, auction-level target construction, a previous-price baseline,
and a chronological evaluation with an explicit publication delay. This notebook reproduces that work
from the supplied bid data and explains the results. **It is a baseline study; no supervised or
reinforcement-learning model has been trained yet.**

**Presentation route:** 1. Problem → 2. Data → 3. Baseline → 4. Evaluation → 5. Results → 6. Next steps.

> **Snapshot headline:** 5,643 regular auctions; 5,043 / 5,055 test forecasts available (99.76%);
> overall log10 MAE 0.1116 and RMSE 0.2018. All figures and tables below are recomputed.

**How to use:** Open with the project's `.venv` Python kernel. Outputs are already embedded for presentation.
To reproduce, install `requirements-notebooks.txt` from the repository root and use **Restart Kernel → Run All**.
The notebook needs `data/offers/` and `src/`; it works when launched from the repository root or `notebooks/`.
It does not modify raw data or overwrite saved runs. Initial baseline computation can take a minute or two.
""")

md(r"""
## 1. What are we trying to predict?

Swissgrid procures reserve **capacity** to help balance the electricity system. We study **Track A:
aFRR / SRL** (automatic frequency restoration reserve), with upward and downward products.

| Concept | Meaning for this project |
|:--|:--|
| Upwards | A provider can increase production or reduce consumption. |
| Downwards | A provider can reduce production or increase consumption. |
| Daily auction | One 4-hour delivery block, separately for each direction. |
| Weekly auction | One delivery week, separately for each direction. |
| Marginal price | Highest accepted bid price in one auction. |
| Prediction time | Before the auction's gate closure, using only already available information. |

These auctions are **pay-as-bid**: accepted providers are paid their own bid prices. The marginal price
is the acceptance threshold, not a uniform payment to all accepted bidders. Prices are in **CHF/MW
for the whole delivery period**, not CHF/MWh. Weekly and 4-hour prices are therefore not directly
comparable; a week spans 42 four-hour blocks.

The supplied aFRR data contains **accepted bids only**. We can construct the marginal price, but we
cannot observe the rejected side of the order book. Anticipated auctions, bought a year ahead, are excluded.

*Source: Carina Power, “CS-433 ML4Science project: forecasting the marginal price of Swissgrid's
control-power auctions,” November 2026, sections 1–4 (the supplied project brief).*
""")

code(r"""
from pathlib import Path
from importlib.metadata import version
import sys

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.dates as mdates
from matplotlib.ticker import LogLocator, FuncFormatter, NullFormatter
from IPython.display import display, Markdown

# Locate the project without depending on one user's absolute paths.
ROOT = next((p for p in [Path.cwd(), *Path.cwd().parents]
             if (p / 'src' / 'baseline.py').is_file() and (p / 'data' / 'offers').is_dir()), None)
if ROOT is None:
    raise FileNotFoundError('Open this notebook inside the project containing src/ and data/offers/.')
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.data_processing import load_offers, filter_offers, build_targets, inspect_data, SERIES_COLUMNS
from src.baseline import PersistenceBaseline
from src.evaluation import select_test_auctions, check_references, evaluate_predictions

TEST_START = '2025-01-01'
TEST_BOUNDARY = 'date'  # Delivery date; eligibility still uses UTC gate closure.
LOG_EPSILON = 0.0      # No offset or clipping: evaluate positive price pairs.
SAVED_RUN = ROOT / 'results' / 'review_2026_12_03'
GROUPS = [('daily', 'upwards'), ('daily', 'downwards'),
          ('weekly', 'upwards'), ('weekly', 'downwards')]
COLORS = {'upwards': '#176B91', 'downwards': '#C76035'}

plt.rcParams.update({
    'figure.figsize': (11, 4.3), 'figure.dpi': 120, 'savefig.dpi': 160,
    'axes.spines.top': False, 'axes.spines.right': False,
    'axes.titleweight': 'bold', 'axes.titlesize': 12, 'axes.labelsize': 10,
    'font.size': 10, 'axes.grid': True, 'grid.alpha': 0.18,
    'axes.axisbelow': True, 'figure.facecolor': 'white',
})
pd.set_option('display.max_columns', 15)

def table(frame, formats=None):
    # Small, readable tables for the presentation.
    display(frame.style.format(formats or {}, na_rep='—').hide(axis='index'))

def group_rows(frame, frequency, direction):
    return frame.loc[frame.auction_frequency.eq(frequency) & frame.direction.eq(direction)]

print('Environment:', ', '.join(f'{p} {version(p)}' for p in ['pandas', 'numpy', 'pyarrow', 'matplotlib']))
print(f'Test boundary: delivery date >= {TEST_START}; publication delay: 2 hours; log offset: {LOG_EPSILON}')
""")

md(r"""
## 2. From published bids to a modelling dataset

Each Parquet row is a **bid**, not an independent auction. Several rows can share an `auction_id`.
The folder layout adds `auction_type` and `year` as Hive partition columns.

Our preparation is: **load aFRR → exclude anticipated auctions → validate metadata and prices →
group accepted bids → keep one maximum price per auction**.

For auction $A$, the target is
\[
y_A = \max_{i\in A,\;\mathrm{accepted}_i=\mathrm{True}} \mathrm{power\_price}_i.
\]

The code checks that bid rows within an auction agree on metadata. It rejects missing/invalid accepted
prices, inconsistent metadata, unexpected units, and auctions without accepted bids. It does not
silently impute unknown target prices.
""")

code(r"""
offers = load_offers(ROOT / 'data' / 'offers')
regular_offers = filter_offers(offers)
targets = build_targets(offers)
quality = inspect_data(offers, 'power_price')

flow = pd.DataFrame([
    ['Published aFRR data', len(offers), offers.auction_id.nunique()],
    ['Excluded anticipated auctions', len(offers) - len(regular_offers),
     offers.auction_id.nunique() - regular_offers.auction_id.nunique()],
    ['Regular aFRR bids', len(regular_offers), regular_offers.auction_id.nunique()],
    ['Auction-level targets', len(targets), targets.auction_id.nunique()],
], columns=['Stage', 'Rows', 'Unique auctions'])
table(flow, {'Rows': '{:,.0f}', 'Unique auctions': '{:,.0f}'})

quality_table = pd.DataFrame([
    ['Missing cells in loaded aFRR bids', int(offers.isna().sum().sum())],
    ['Exact duplicate bid rows', int(offers.duplicated().sum())],
    ['Rejected aFRR bids', int((~offers.accepted).sum())],
    ['Duplicate auction IDs after aggregation', int(targets.auction_id.duplicated().sum())],
    ['Nonpositive auction target prices', int(targets.marginal_price.le(0).sum())],
], columns=['Quality check', 'Count'])
table(quality_table, {'Count': '{:,.0f}'})
""")

md(r"""
**Reading the checks.** Repeated auction IDs at bid level are expected. Exact duplicate bid rows are a
separate issue: they do not alter a maximum-price target, so we keep the source data unchanged. Their
provenance must be checked before using bid counts or total volumes as features; indistinguishable
rows might represent separate bids. The current target table has one row per auction.

### What information is available?

| Fields | Role | Known before the target auction closes? |
|:--|:--|:--|
| `auction_id`, direction, frequency, block | Identify the auction and its series | Yes |
| `date`, gate closure, calendar fields | Delivery and timing information | Schedule/calendar information |
| Current auction's prices and bid volumes | Construct the target after publication | **No: never used as current-auction predictors** |
| Earlier auction's marginal price | Baseline input | Only after its closure + 2 hours |
| Earlier auction's published bid shape | Possible future features | Only after publication; not used yet |

The baseline currently uses only series identity, timing, and historical marginal prices.
Calendar effects, volumes, and other-direction prices are not model features yet.
""")

code(r"""
# Compact example: one auction with multiple published bids.
example_id = regular_offers.groupby('auction_id').size().sort_index().loc[lambda s: s > 1].index[0]
example_bids = regular_offers.loc[regular_offers.auction_id.eq(example_id)].sort_values('power_price')
display(Markdown(f'**Target construction example — `{example_id}`**'))
table(example_bids[['power_price', 'offered_volume', 'accepted']].rename(columns={
    'power_price': 'Bid price (CHF/MW)', 'offered_volume': 'Offered MW', 'accepted': 'Accepted'}),
    {'Bid price (CHF/MW)': '{:,.2f}'})
example_target = targets.loc[targets.auction_id.eq(example_id), 'marginal_price'].iloc[0]
display(Markdown(f'The target is the highest accepted price: **{example_target:,.2f} CHF/MW**.'))
""")

md(r"""
### 2.1 Coverage in time: weekly and daily histories differ

We distinguish **delivery date** from **gate closure**. The former defines the test-period boundary
in this experiment; the latter controls what information a forecast is allowed to use.
The plot shows counts of observed auctions, not a guarantee that every scheduled auction is present.
""")

code(r"""
coverage = targets.groupby(['auction_frequency', 'direction']).agg(
    Auctions=('auction_id', 'size'), First_delivery=('date', 'min'), Last_delivery=('date', 'max')
).reset_index()
coverage['Before test'] = [len(group_rows(targets, f, d).query('date < @TEST_START'))
                           for f, d in zip(coverage.auction_frequency, coverage.direction)]
coverage['In test'] = coverage.Auctions - coverage['Before test']
coverage['Longest gap (days)'] = [
    group_rows(targets, f, d).date.drop_duplicates().sort_values().diff().max().days
    for f, d in zip(coverage.auction_frequency, coverage.direction)
]
table(coverage.rename(columns={'auction_frequency': 'Frequency', 'direction': 'Direction',
                               'First_delivery': 'First delivery', 'Last_delivery': 'Last delivery'}),
      {'First delivery': '{:%Y-%m-%d}', 'Last delivery': '{:%Y-%m-%d}'})

months = pd.date_range(targets.date.min().to_period('M').start_time,
                       targets.date.max().to_period('M').start_time, freq='MS')
fig, axes = plt.subplots(2, 1, figsize=(11, 5.6), sharex=True, layout='constrained')
for ax, frequency in zip(axes, ['weekly', 'daily']):
    for direction in ['upwards', 'downwards']:
        s = group_rows(targets, frequency, direction).set_index('date').resample('MS').size()
        ax.plot(months, s.reindex(months, fill_value=0), color=COLORS[direction],
                label=direction.capitalize(), linewidth=1.7, alpha=0.85,
                linestyle='-' if direction == 'upwards' else '--')
    ax.axvspan(pd.Timestamp(TEST_START), targets.date.max(), color='#DFEAF0', alpha=0.55)
    ax.axvline(pd.Timestamp(TEST_START), color='#526571', linestyle=':', label='Test starts')
    ax.set(title=f'{frequency.capitalize()} auctions', ylabel='Auctions / month')
    ax.legend(loc='upper left', ncols=3, fontsize=9)
axes[-1].set_xlabel('Delivery month · final month is incomplete')
fig.suptitle('Weekly history starts in 2019; daily history starts inside the test period', fontsize=14)
plt.show()
""")

md(r"""
**Takeaway.** In this snapshot, weekly observations begin on **7 January 2019**. Daily observations
begin only on **30 September 2025**, after the test boundary. We therefore have **no pre-2025 daily
training history** in this dataset. A future supervised model must explicitly address this limited
daily history. The last regular delivery date is **10 November 2026**; this is not a full 2026 sample.

The weekly data also has a **140-day gap between observed delivery dates in early 2023**. This is
a gap in the supplied observations; we have not established its cause. The baseline has no maximum
reference-age limit and can use an older reference across a gap. Missing weekly dates are left as
gaps in the price plot below, rather than connected by a line or filled with invented prices.

### 2.2 Price levels and why we use logarithms

The following descriptive plots use all regular auctions, including the test period. They explain
the dataset; they are not used to tune the baseline. Frequencies are separated because delivery
durations differ. Logarithms make proportional changes visible over a wide price range.
""")

code(r"""
price_summary = targets.groupby(['auction_frequency', 'direction']).marginal_price.agg(
    Minimum='min', Median='median', P90=lambda x: x.quantile(.90), Maximum='max'
).reset_index()
table(price_summary, {c: '{:,.2f}' for c in ['Minimum', 'Median', 'P90', 'Maximum']})

fig, axes = plt.subplots(1, 2, figsize=(11, 4), layout='constrained')
for ax, frequency in zip(axes, ['daily', 'weekly']):
    values = np.log10(targets.loc[targets.auction_frequency.eq(frequency), 'marginal_price'])
    bins = np.linspace(values.min(), values.max(), 32)
    for direction in ['upwards', 'downwards']:
        s = group_rows(targets, frequency, direction).marginal_price
        ax.hist(np.log10(s), bins=bins, weights=np.ones(len(s)) / len(s),
                histtype='step', linewidth=2, color=COLORS[direction], label=direction.capitalize())
    ax.set(title=f'{frequency.capitalize()} · all regular auctions',
           xlabel='log10(price in CHF/MW for delivery period)', ylabel='Share of group / bin')
    ax.legend()
fig.suptitle('Price distributions span a wide range', fontsize=14)
plt.show()

fig, axes = plt.subplots(2, 1, figsize=(11, 6), layout='constrained')
for ax, frequency in zip(axes, ['weekly', 'daily']):
    for direction in ['upwards', 'downwards']:
        s = group_rows(targets, frequency, direction).groupby('date').marginal_price.median()
        cadence = 'W-MON' if frequency == 'weekly' else 'D'
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq=cadence))
        ax.plot(s.index, s, color=COLORS[direction], linewidth=1.2,
                label=direction.capitalize(), alpha=.85)
    ax.set_yscale('log')
    ax.set(title=f'{frequency.capitalize()} · median across available auctions per delivery date',
           ylabel='CHF/MW · log scale', xlabel='Delivery date')
    ax.legend(ncols=2)
fig.suptitle('Observed price levels change over time', fontsize=14)
plt.show()
""")

md(r"""
**How to read these figures.** The daily time-series lines summarize up to six blocks per direction
on a date; they are **not** individual model targets. Weekly lines represent weekly auctions. Both
panels have their own time and price ranges. We observe changing price levels, but these descriptive
plots alone do not identify their economic causes.

## 3. Baseline A: the latest available price in the same series

A series is identified by **direction × frequency × time block** within aFRR. There are twelve
daily series (six blocks × two directions) and two weekly series.

Let $t_A$ be target auction $A$'s gate closure. A historical auction $B$ is eligible only if
\[
\mathrm{series}(B)=\mathrm{series}(A),\qquad t_B+2\text{ hours}\leq t_A.
\]
Choose the latest eligible auction $B^*$ and forecast
\[
\widehat y_A = y_{B^*}.
\]

This is a **persistence forecast**: it assumes the most recent observable price remains informative.
It has no learned coefficients, training loss, or tuned hyperparameters. Calling `fit` stores validated
history. At prediction time the code filters that history separately for every target, so later results
cannot inform earlier forecasts even though the full historical table is stored in memory.

- Same-time auctions cannot see each other's outcomes.
- “Previous” means **latest published and eligible**, not simply the previous delivery date or row.
- If no eligible same-series auction exists, the prediction is missing (`NaN`); there is no fallback.
- Availability ties are broken deterministically by auction ID. No same-series closure ties occur in this snapshot.

**Implemented in:** `src/baseline.py`; metadata and target validation in `src/data_processing.py`.
""")

md(r"""
## 4. Evaluation protocol and leakage checks

We evaluate auctions with **delivery date ≥ 1 January 2025** through the end of the data. Historical
outcomes from within the test period may be used once published: this simulates an updating forecast
in chronological time, rather than forecasting the entire test period once on 1 January 2025.
There is no random train/test split. A persistence model needs no monthly parameter refitting.

The forecast method receives **metadata only** for requested auctions. Actual target prices are
joined afterwards for scoring. The audit independently checks reference IDs, series membership,
timestamps, availability, absence of self-reference, and the copied historical price.
""")

code(r"""
model = PersistenceBaseline().fit(targets)
test_targets = select_test_auctions(targets, test_start=TEST_START, boundary=TEST_BOUNDARY)
forecast_columns = ['auction_id', 'date', 'gate_closure_time_utc', *SERIES_COLUMNS]
forecasts = model.predict_with_references(test_targets[forecast_columns])
check_references(forecasts, targets)
diagnostics, metrics = evaluate_predictions(forecasts, test_targets, log_epsilon=LOG_EPSILON)

assert forecasts.auction_id.is_unique
assert set(forecasts.auction_id) == set(test_targets.auction_id)
used = diagnostics.loc[~diagnostics.missing_reference].copy()
assert used.reference_available_at.le(used.gate_closure_time_utc).all()
assert not used.auction_id.eq(used.reference_auction_id).any()

overall = metrics.loc[metrics.auction_frequency.eq('overall')].iloc[0]
display(Markdown(
    f'**Reference audit passed.** {len(test_targets):,} test rows; '
    f'{int(overall.n_valid_predictions):,} finite predictions; '
    f'{int(overall.n_missing_reference):,} missing historical references.'
))

# Optional reproducibility check against the existing review run.
# This is a comparison only: no existing outputs are overwritten.
if SAVED_RUN.is_dir():
    saved_targets = pd.read_parquet(SAVED_RUN / 'targets.parquet')
    pd.testing.assert_frame_equal(targets, saved_targets)
    saved_forecasts = pd.read_parquet(SAVED_RUN / 'baseline_A.parquet')
    pd.testing.assert_frame_equal(forecasts[saved_forecasts.columns], saved_forecasts)
    pd.testing.assert_frame_equal(diagnostics, pd.read_parquet(SAVED_RUN / 'baseline_A_diagnostics.parquet'))
    pd.testing.assert_frame_equal(metrics, pd.read_csv(SAVED_RUN / 'baseline_A_metrics.csv'),
                                  check_dtype=False, rtol=1e-12, atol=1e-12)
    print('Recomputed targets, forecasts, diagnostics, and metrics match the saved review run.')
else:
    print('No saved review run found; all results above were computed from raw offers.')
""")

md(r"""
### A real forecast, traced back to its source

The example below selects the first scored **upward 00–04 daily auction** chronologically.
The reference's availability must precede the target's closure. Its price is copied without using
the target outcome; the actual target price is shown only to explain evaluation.
""")

code(r"""
example = used.loc[used.auction_frequency.eq('daily') & used.direction.eq('upwards')
                   & used.time_block.eq('00_04')].sort_values('gate_closure_time_utc').iloc[0]
reference = targets.set_index('auction_id').loc[example.reference_auction_id]
trace = pd.DataFrame([
    ['Historical reference', reference.name, reference.gate_closure_time_utc,
     reference.available_at, reference.marginal_price],
    ['Target auction', example.auction_id, example.gate_closure_time_utc,
     example.gate_closure_time_utc + pd.Timedelta(hours=2), example.marginal_price],
], columns=['Role', 'Auction ID', 'Gate closure (UTC)', 'Result available (UTC)', 'Actual CHF/MW'])
table(trace, {'Actual CHF/MW': '{:.2f}'})
display(Markdown(f'Forecast: **{example.marginal_price_pred:.2f} CHF/MW**; '
                 f'actual: **{example.marginal_price:.2f} CHF/MW**. '
                 'The target outcome becomes available only after its own closure.'))
""")

md(r"""
### Metrics: proportional error, evaluated separately by group

For each valid forecast/actual pair,
\[
e_A = \log_{10}(\widehat y_A)-\log_{10}(y_A)
    = \log_{10}(\widehat y_A/y_A),
\quad \mathrm{MAE}=\frac{1}{N}\sum_A |e_A|,
\quad \mathrm{RMSE}=\sqrt{\frac{1}{N}\sum_A e_A^2}.
\]

Lower is better. A positive signed error means overprediction; a negative error means underprediction.
An absolute log10 error of 0.1 corresponds to a price ratio of about 1.26; an error of 1 corresponds
to a factor of 10. **A log10 MAE of 0.1 is not a 10% mean percentage error.** RMSE gives large misses
more weight than MAE.

Only finite, strictly positive pairs are scored. There are no zero or negative target prices here, so
the only unscored rows are missing forecasts. We report coverage alongside errors. The pooled overall
metric weights each auction equally; it is not an equal-weight average of the four group metrics.
""")

md(r"""
## 5. Results
### 5.1 Forecast coverage and performance

The table includes all four required groups. The overall row is supplementary because daily auctions
greatly outnumber weekly auctions. Counts of scored observations matter when comparing groups.
""")

code(r"""
result_table = metrics[['auction_frequency', 'direction', 'n_auctions', 'n_log_evaluated',
                        'n_missing_reference', 'prediction_coverage', 'mae_log10', 'rmse_log10']].copy()
result_table.columns = ['Frequency', 'Direction', 'Test auctions', 'Scored',
                        'Missing forecast', 'Coverage', 'MAE log10', 'RMSE log10']
table(result_table, {'Test auctions': '{:,.0f}', 'Scored': '{:,.0f}',
                     'Coverage': '{:.2%}', 'MAE log10': '{:.4f}', 'RMSE log10': '{:.4f}'})

groups = metrics.loc[metrics.auction_frequency.ne('overall')].copy()
labels = [f'{f.capitalize()}\n{d} (n={int(n):,})'
          for f, d, n in zip(groups.auction_frequency, groups.direction, groups.n_log_evaluated)]
x = np.arange(len(groups))
fig, ax = plt.subplots(figsize=(11, 4.4), layout='constrained')
for offset, column, label, color in [(-.19, 'mae_log10', 'MAE', '#176B91'),
                                      (.19, 'rmse_log10', 'RMSE', '#7C91A0')]:
    bars = ax.bar(x + offset, groups[column], width=.36, label=label, color=color)
    ax.bar_label(bars, fmt='%.3f', padding=4, fontsize=9)
ax.set_xticks(x, labels)
ax.set(ylabel='Error in log10 price · lower is better',
       title='Daily downward auctions have the largest persistence errors',
       ylim=(0, groups.rmse_log10.max() * 1.25))
ax.legend(loc='upper right')
ax.grid(axis='x', visible=False)
plt.show()
""")

md(r"""
**Interpretation.** Persistence performs best, by these error measures, on weekly upward auctions and
worst on daily downward auctions. The substantial gap between RMSE and MAE indicates that some
forecasts have much larger errors than others. This is descriptive evidence, not a statistical
significance test or proof of profitability. Weekly group estimates use only 97 test observations each.

### 5.2 Why are 12 forecasts missing?

On the first observed daily delivery date, each of the twelve series lacks a previous published price.
We preserve these rows in the prediction output, mark them missing, and exclude them from metric
denominators. A complete operational submission would need an explicitly justified fallback.
""")

code(r"""
missing = diagnostics.loc[diagnostics.missing_reference]
missing_summary = missing.groupby(['date', 'auction_frequency', 'direction']).agg(
    Missing_forecasts=('auction_id', 'size'), Blocks=('time_block', lambda x: ', '.join(sorted(x)))
).reset_index()
table(missing_summary, {'date': '{:%Y-%m-%d}'})
display(Markdown(f'**Coverage: {overall.prediction_coverage:.2%}.** '
                 f'{int(overall.n_log_evaluated):,} forecasts enter the metrics; '
                 f'{int(overall.n_missing_reference):,} do not. No missing forecasts are filled using future values.'))
""")

md(r"""
### 5.3 Actual versus predicted prices

Each point is one scored auction. Both axes are logarithmic, with matching ranges within each panel.
Points on the diagonal are exact predictions. Above the diagonal the baseline overpredicts; below it
the baseline underpredicts. All scored observations are shown, without clipping outliers.
""")

code(r"""
scored = diagnostics.loc[diagnostics.valid_log_pair].copy()
fig, axes = plt.subplots(2, 2, figsize=(10.5, 8), layout='constrained')
for ax, (frequency, direction) in zip(axes.flat, GROUPS):
    g = group_rows(scored, frequency, direction)
    lo = min(g.marginal_price.min(), g.marginal_price_pred.min()) * .75
    hi = max(g.marginal_price.max(), g.marginal_price_pred.max()) * 1.3
    ax.scatter(g.marginal_price, g.marginal_price_pred, s=11, alpha=.3,
               color=COLORS[direction], edgecolors='none', rasterized=True)
    ax.plot([lo, hi], [lo, hi], color='#333333', linestyle='--', linewidth=1, label='Perfect prediction')
    ax.set(xscale='log', yscale='log', xlim=(lo, hi), ylim=(lo, hi),
           title=f'{frequency.capitalize()} {direction} · n={len(g):,}',
           xlabel='Actual CHF/MW', ylabel='Predicted CHF/MW')
    ax.set_aspect('equal', adjustable='box')
    # Sparse, plain-number labels avoid overlapping scientific-notation ticks.
    for axis in [ax.xaxis, ax.yaxis]:
        axis.set_major_locator(LogLocator(base=10, subs=(1, 2, 5) if frequency == 'weekly' else (1,)))
        axis.set_major_formatter(FuncFormatter(lambda value, pos: f'{value:,.0f}'))
        axis.set_minor_formatter(NullFormatter())
    ax.legend(fontsize=8, loc='upper left')
fig.suptitle('Persistence follows price levels, but misses some changes sharply', fontsize=14)
plt.show()
""")

md(r"""
### 5.4 What does a forecast look like through time?

We show the **last eight weeks** for one fixed daily series: the 08–12 block, separately in each
direction. This window is selected by date, not by forecast accuracy. The scores above still use all
blocks and all eligible test dates. Both panels use log price scales so proportional changes are visible.
""")

code(r"""
window_end = diagnostics.loc[diagnostics.auction_frequency.eq('daily'), 'date'].max()
window_start = window_end - pd.Timedelta(weeks=8)
fig, axes = plt.subplots(2, 1, figsize=(11, 6.2), sharex=True, layout='constrained')
for ax, direction in zip(axes, ['upwards', 'downwards']):
    g = group_rows(diagnostics, 'daily', direction)
    g = g.loc[g.time_block.eq('08_12') & g.date.between(window_start, window_end)].sort_values('date')
    ax.plot(g.date, g.marginal_price, label='Actual', color=COLORS[direction], linewidth=1.8)
    ax.plot(g.date, g.marginal_price_pred, label='Baseline forecast', color='#4B5563',
            linestyle='--', linewidth=1.4)
    ax.set(yscale='log', ylabel='CHF/MW · log scale', title=f'Daily {direction} · 08–12 block')
    ax.legend(ncols=2, loc='upper right')
axes[-1].xaxis.set_major_locator(mdates.WeekdayLocator(interval=2))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%d %b %Y'))
axes[-1].set_xlabel('Delivery date')
fig.suptitle('A previous-price forecast reacts only after new results become available', fontsize=14)
plt.show()
""")

md(r"""
### 5.5 Is performance stable over the test period?

Monthly MAE reveals variation hidden by one aggregate score. The grouping uses **delivery month**.
Missing months are left as gaps, never filled with zero error. Weekly monthly estimates contain only
a handful of auctions, and the first daily month and final month are partial; they should be interpreted cautiously.
""")

code(r"""
scored['month'] = scored.date.dt.to_period('M').dt.to_timestamp()
scored['abs_log10_error'] = scored.log10_error.abs()
monthly = scored.groupby(['month', 'auction_frequency', 'direction']).agg(
    mae=('abs_log10_error', 'mean'), n=('auction_id', 'size')).reset_index()
test_months = pd.date_range(pd.Timestamp(TEST_START), targets.date.max().to_period('M').start_time, freq='MS')
fig, axes = plt.subplots(2, 1, figsize=(11, 6), sharex=True, sharey=True, layout='constrained')
for ax, frequency in zip(axes, ['daily', 'weekly']):
    for direction in ['upwards', 'downwards']:
        g = group_rows(monthly, frequency, direction).set_index('month').reindex(test_months)
        ax.plot(g.index, g.mae, marker='o', markersize=4, linewidth=1.4,
                color=COLORS[direction], label=direction.capitalize())
    ax.set(title=f'{frequency.capitalize()} auctions', ylabel='Monthly MAE · log10')
    ax.legend(ncols=2, loc='upper left')
axes[-1].xaxis.set_major_locator(mdates.MonthLocator(interval=3))
axes[-1].xaxis.set_major_formatter(mdates.DateFormatter('%b %Y'))
axes[-1].set_xlabel('Delivery month · first daily month and last month are partial')
fig.suptitle('Error varies across months; the overall average hides this variation', fontsize=14)
plt.show()
monthly_counts = monthly.groupby(['auction_frequency', 'direction']).n.agg(['min', 'max']).reset_index()
monthly_counts.columns = ['Frequency', 'Direction', 'Smallest monthly scored sample', 'Largest monthly scored sample']
table(monthly_counts)
""")

md(r"""
### 5.6 Large misses deserve inspection

The table shows the five largest **absolute log errors** across scored auctions. This is a diagnostic
selection, not a representative sample. The ratio is forecast / actual: above 1 means overprediction.
We should investigate these episodes before attributing them to particular market events.
""")

code(r"""
worst = scored.nlargest(5, 'abs_log10_error').copy()
worst['Forecast / actual'] = worst.marginal_price_pred / worst.marginal_price
worst_table = worst[['date', 'auction_frequency', 'direction', 'time_block',
                     'marginal_price', 'marginal_price_pred', 'Forecast / actual', 'log10_error']].copy()
worst_table.columns = ['Delivery date', 'Frequency', 'Direction', 'Block',
                       'Actual CHF/MW', 'Forecast CHF/MW', 'Forecast / actual', 'Signed log10 error']
table(worst_table, {'Delivery date': '{:%Y-%m-%d}', 'Actual CHF/MW': '{:,.2f}',
                    'Forecast CHF/MW': '{:,.2f}', 'Forecast / actual': '{:.2f}', 'Signed log10 error': '{:+.3f}'})
""")

md(r"""
## 6. What have we achieved, and what remains?

**Completed:** a validated auction-level dataset; an auditable previous-price baseline; chronological
information filtering with a two-hour delay; group-level log-price evaluation; and a prediction export.
Recomputing the pipeline in this notebook reproduces the saved results.

**What the results support:** daily downward auctions are the hardest group for persistence in this
sample; weekly upward auctions have the smallest observed errors; some large misses remain. These
are the reference scores that future models must be compared against on the same evaluation rows.

**Limitations:**

- Daily history starts inside the test period; the first twelve daily targets cannot use a same-series lag.
- Weekly test groups are small. Auctions sharing a date or sitting are dependent; raw counts do not
  imply that observations are statistically independent.
- MAE/RMSE do not measure realized bidding revenue. Over- and underprediction have different economic
  consequences, but our current metrics are symmetric. No trading-profit claim is made.
- This is a historical evaluation using the supplied timestamps and an assumed two-hour publication
  delay; it is not a live deployment or an audit of actual publication times.
- The aFRR data does not reveal rejected bids or identified bidder strategies.
- No supervised model, uncertainty interval, external-data model, or adaptive-bidder simulation is implemented.

**Next work, in order:**

1. Resolve the initial missing-forecast policy and test-fixture inconsistencies before a final submission.
2. Build one supervised model with publication-safe lagged prices, rolling historical summaries, and
   calendar features. Choose model settings with chronological validation; do not tune on these test results.
3. Compare against this baseline using identical test rows, coverage reporting, and monthly evaluation.
4. Follow the brief's learning-bidders direction after the supervised benchmark; discuss how to handle
   the unobserved rejected side for aFRR. Quantile predictions are an optional extension.

**Discussion points:** What fallback should be used when no daily history exists? How should
we validate a supervised daily model given that its history starts in the test period? What scope of
learning-bidder simulation is expected for the aFRR track?
""")

md(r"""
## Appendix · Reproducibility and project files

| File | Responsibility |
|:--|:--|
| `src/data_processing.py` | Load, filter, validate, and construct auction targets. |
| `src/baseline.py` | Select eligible historical references and copy their prices. |
| `src/evaluation.py` | Select test auctions, audit references, and calculate metrics. |
| `src/pipeline.py` | Run the complete workflow and export a new result directory. |
| `results/review_2026_12_03/baseline_A.parquet` | One row per test auction: ID, forecast, model name. |
| `results/review_2026_12_03/baseline_A_diagnostics.parquet` | Actuals, references, availability, and errors. |
| `results/review_2026_12_03/baseline_A_metrics.csv` | Four group scores plus the pooled overall row. |
| `results/review_2026_12_03/baseline_A_report.json` | Data quality, scope, timing settings, and audit status. |

**Reproduce from the repository root:**

```bash
python -m pip install -r requirements-notebooks.txt
# Select that Python environment as the notebook kernel, then Run All.
```

**Export a separate fresh run (optional; choose an unused directory):**

```bash
python -m src.pipeline --offers data/offers --output-dir results/baseline_presentation_run
```

The notebook itself does not create or overwrite experiment files. Its embedded outputs allow review
without executing code; reproducing them requires the supplied data, which is excluded from Git.

**Testing status at the 3 December 2026 review:** 35 tests passed and 3 failed. Two tests request a
`date` override that the shared fixture does not accept; one expects nine auctions although its fixture
creates thirteen eligible auctions. `tests/test_baseline.py` is currently empty. The successful reference
audit and saved-result comparison in this notebook do not mean the entire test suite passes.

**Sources:** supplied Carina Power project brief (November 2026), supplied `data/offers/` Parquet data,
and the repository modules listed above. No external data or invented observations are used.
""")

for i, cell in enumerate(cells):
    cell['id'] = f'baseline-{i:02d}'
    cell['source'] = cell['source'].splitlines(keepends=True)
nb = {'cells': cells, 'metadata': {
    'kernelspec': {'display_name': 'Python 3 (project .venv)', 'language': 'python', 'name': 'python3'},
    'language_info': {'name': 'python'},
}, 'nbformat': 4, 'nbformat_minor': 5}
path = Path('notebooks/baseline_presentation.ipynb')
path.write_text(json.dumps(nb, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')
print(f'Created {path}: {len(cells)} cells')
