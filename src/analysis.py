import numpy as np
import pandas as pd

from .bidding.market import build_market
from .data_processing import SERIES_COLUMNS, filter_offers

SEGMENTS = ["daily upwards", "daily downwards", "weekly upwards", "weekly downwards"]
BOOK_SHARE_BINS = [0.0, 0.1, 0.3, 0.6, 1.0]


def auction_table(offers):
    """One row per regular auction with its order-book statistics and a segment label."""
    auctions = build_market(offers)
    auctions["segment"] = auctions.auction_frequency + " " + auctions.direction
    auctions["n_offers"] = auctions.book_n_bids
    auctions["volume_mw"] = auctions.book_volume_mw
    # Unweighted inter-quartile range of the accepted prices (0 with a single offer).
    auctions["price_iqr"] = auctions.book_prices.map(lambda p: float(np.percentile(p, 75) - np.percentile(p, 25)))
    auctions["date"] = pd.to_datetime(auctions.date)
    return auctions


def segment_summary(auctions):
    """Size of the four segments: auctions, period, offers per auction, volume, price."""
    table = auctions.groupby("segment").agg(
        auctions=("auction_id", "size"), first_delivery=("date", "min"), last_delivery=("date", "max"),
        median_offers=("n_offers", "median"), single_offer_share=("n_offers", lambda s: float((s == 1).mean())),
        median_volume_mw=("volume_mw", "median"), median_marginal_price=("marginal_price", "median"))
    return table.reindex(SEGMENTS)


def price_by_block(auctions):
    """Median daily marginal price per direction, day type and time block (CHF/MW)."""
    daily = auctions[auctions.auction_frequency.eq("daily")]
    return daily.pivot_table(index=["direction", "day_type"], columns="time_block", values="marginal_price",
                             aggfunc="median")


def direction_pairs(auctions):
    """Upward and downward prices of the same product (same delivery date and block).

    Returns (pairs, Spearman rank correlation per frequency)."""
    keys = ["auction_frequency", "date", "time_block"]
    wide = auctions.pivot_table(index=keys, columns="direction", values="marginal_price").dropna().reset_index()
    correlation = wide.groupby("auction_frequency").apply(
        lambda g: g.upwards.corr(g.downwards, method="spearman"), include_groups=False)
    return wide, correlation


def weekly_monthly_prices(auctions, direction):
    """Median weekly marginal price per year (rows) and month (columns), in CHF/MW."""
    weekly = auctions[auctions.auction_frequency.eq("weekly") & auctions.direction.eq(direction)]
    return weekly.pivot_table(index=weekly.date.dt.year, columns=weekly.date.dt.month, values="marginal_price",
                              aggfunc="median").reindex(columns=range(1, 13))


def with_previous_auction(auctions):
    """Add the price (and book share) of the previous auction of the same series, and the
    log10 change from one auction to the next (gate-closure order)."""
    ordered = auctions.sort_values(["gate_closure_time_utc", "auction_id"]).copy()
    grouped = ordered.groupby(SERIES_COLUMNS, sort=False)
    ordered["previous_price"] = grouped.marginal_price.shift(1)
    ordered["previous_share_near_marginal"] = grouped.book_share_near_marginal.shift(1)
    ordered["log10_change"] = np.log10(ordered.marginal_price / ordered.previous_price)
    return ordered


def persistence(auctions):
    """Spearman rank correlation between consecutive prices of the same series, per segment."""
    ordered = with_previous_auction(auctions).dropna(subset=["previous_price"])
    return ordered.groupby("segment").apply(
        lambda g: g.marginal_price.corr(g.previous_price, method="spearman"), include_groups=False).reindex(SEGMENTS)


def book_shape_effect(auctions, bins=BOOK_SHARE_BINS):
    """Median change to the NEXT auction of the series, by the share of the accepted volume
    priced within 10 % of the marginal price (book_share_near_marginal)."""
    ordered = with_previous_auction(auctions).dropna(subset=["previous_price"])
    ordered["share_bin"] = pd.cut(ordered.previous_share_near_marginal, bins, include_lowest=True)
    table = ordered.groupby(["auction_frequency", "share_bin"], observed=True).agg(
        auctions=("auction_id", "size"), median_log10_change=("log10_change", "median"))
    table["median_change_pct"] = 10 ** table.median_log10_change - 1
    return table


def spearman_table(auctions):
    """Rank correlations between offers, volume, price dispersion (IQR) and marginal price."""
    pairs = {"volume - n offers": ("volume_mw", "n_offers"),
             "n offers - dispersion (IQR)": ("n_offers", "price_iqr"),
             "n offers - dispersion, auctions with >= 3 offers": ("n_offers", "price_iqr"),
             "dispersion - marginal price": ("price_iqr", "marginal_price"),
             "volume - marginal price": ("volume_mw", "marginal_price")}
    rows = {}
    for label, (a, b) in pairs.items():
        frame = auctions[auctions.n_offers >= 3] if ">= 3" in label else auctions
        rows[label] = frame.groupby("segment").apply(lambda g: g[a].corr(g[b], method="spearman"),
                                                      include_groups=False).reindex(SEGMENTS)
    return pd.DataFrame(rows).T


def yearly_weekly_correlation(auctions, a="n_offers", b="price_iqr"):
    """Spearman correlation of two auction statistics, per year and direction (weekly auctions)."""
    weekly = auctions[auctions.auction_frequency.eq("weekly")]
    return weekly.groupby([weekly.date.dt.year, "direction"]).apply(
        lambda g: g[a].corr(g[b], method="spearman"), include_groups=False).unstack()


def data_caveats(offers):
    """Facts about what the published data do and do not contain."""
    regular = filter_offers(offers)
    return pd.Series({
        "aFRR bid rows (all auctions)": len(offers),
        "rows of regular (non-anticipated) auctions": len(regular),
        "regular auctions": regular.auction_id.nunique(),
        "share of rows marked accepted": float(regular.accepted.mean()),
        "offered volume always equals awarded volume": bool((regular.offered_volume == regular.awarded_volume).all()),
        "exactly identical rows (all aFRR rows)": int(offers.duplicated().sum()),
        "exactly identical rows (regular auctions)": int(regular.duplicated().sum()),
        "supplier identifier available": any("supplier" in c or "bidder" in c for c in offers.columns),
    })
