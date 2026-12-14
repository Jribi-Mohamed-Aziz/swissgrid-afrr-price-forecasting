import numpy as np
import pandas as pd

SERIES = ["direction", "auction_frequency", "time_block"]
BLOCKS = ["00_04", "04_08", "08_12", "12_16", "16_20", "20_24"]
DAY_TYPES = ["workday", "saturday", "sunday_holiday"]
BLOCKS_PER_WEEK = 42  # 7 days x 6 four-hour blocks: weekly price -> per-block scale

FEATURE_FAMILIES = {
    "price": ["has_history", "log_ref", "ref_vs_mean7", "ref_vs_mean30", "std7", "std30",
              "trend7", "info_age_days", "log_n_history"],
    "book": ["ref_book_dispersion", "ref_book_share_near_marginal", "ref_book_log_volume",
             "ref_book_log_n_bids"],
    "calendar": ["is_upwards", "is_weekly", *[f"block_{b}" for b in BLOCKS],
                 *[f"day_{d}" for d in DAY_TYPES], "holiday_share",
                 "dow_sin", "dow_cos", "month_sin", "month_cos"],
    "cross": ["other_direction_vs_ref", "weekly_per_block_vs_ref", "last_sitting_vs_ref"],
    # For weekly auctions only (0 for daily ones): latest published daily level of the
    # same direction compared with the weekly reference price brought to one block.
    "weekly": ["has_daily_history", "daily_level_vs_weekly_ref"],
    # Computed online by the environment from the agent's own revealed outcomes.
    "agent": ["agent_last_accepted_share", "agent_accept_rate10", "agent_capacity_share"],
}


def _asof(targets, history, by, columns):
    """For each target, the latest history row of the same `by` group available by closure."""
    left = targets[["auction_id", "gate_closure_time_utc", *by]].sort_values(
        ["gate_closure_time_utc", "auction_id"], kind="stable")
    # Ties in availability keep the baseline's rule: greatest auction_id wins.
    tie_key = ["auction_id"] if "auction_id" in history and "auction_id" not in columns else []
    right = history[["available_at", *tie_key, *by, *columns]].sort_values(
        ["available_at", *tie_key], kind="stable").drop(columns=tie_key)
    merged = pd.merge_asof(left, right, left_on="gate_closure_time_utc", right_on="available_at",
                           by=by or None, direction="backward", allow_exact_matches=True)
    return merged.set_index("auction_id")[columns].reindex(targets.auction_id).to_numpy()


def _series_history(market):
    """Per-auction statistics INCLUDING that auction, to be joined once it is published."""
    h = market.sort_values(["available_at", "auction_id"], kind="stable").copy()
    h["log_mp"] = np.log10(h.marginal_price.clip(lower=1e-6))
    grouped = h.groupby(SERIES, sort=False).log_mp
    for window in (7, 30):
        h[f"mean{window}"] = grouped.transform(lambda s, w=window: s.rolling(w, min_periods=1).mean())
        h[f"std{window}"] = grouped.transform(lambda s, w=window: s.rolling(w, min_periods=2).std()).fillna(0.0)
    h["lag6"] = grouped.shift(6)
    h["n_history"] = h.groupby(SERIES, sort=False).cumcount() + 1
    h["book_log_volume"] = np.log10(h.book_volume_mw)
    h["book_log_n_bids"] = np.log10(h.book_n_bids)
    return h


def empirical_best_markup(ratios, markups):
    """Markup m maximising m * P(price ratio >= m) on past ratios (price-taker view).

    ratio = marginal price / reference price of past auctions. This is the
    revenue-optimal bid under the empirical distribution: a simple 'probabilistic
    forecast -> decision' comparator.
    """
    ratios = ratios[np.isfinite(ratios)]
    if len(ratios) == 0:
        return 1.0
    expected = [m * np.mean(ratios >= m) for m in markups]
    return float(markups[int(np.argmax(expected))])


def build_features(market, markups=(1.0,), window=60):
    """Return a DataFrame aligned with `market` holding context and all feature families."""
    markups = np.asarray(markups, float)
    out = pd.DataFrame({"auction_id": market.auction_id.to_numpy()})
    h = _series_history(market)

    stats = ["auction_id", "log_mp", "mean7", "mean30", "std7", "std30", "lag6", "n_history",
             "available_at", "book_dispersion", "book_share_near_marginal",
             "book_log_volume", "book_log_n_bids"]
    renamed = h[[*SERIES, *stats]].rename(columns={"auction_id": "ref_auction_id",
                                                   "available_at": "ref_available_at"})
    renamed["available_at"] = renamed.ref_available_at
    cols = [c for c in renamed.columns if c not in SERIES and c != "available_at"]
    values = pd.DataFrame(_asof(market, renamed, SERIES, cols), columns=cols)

    log_ref = values.log_mp.astype(float)
    out["ref_auction_id"] = values.ref_auction_id.to_numpy()
    out["ref_price"] = 10 ** log_ref
    out["has_history"] = log_ref.notna().astype(float)
    out["log_ref"] = log_ref
    out["ref_vs_mean7"] = log_ref - values.mean7.astype(float)
    out["ref_vs_mean30"] = log_ref - values.mean30.astype(float)
    out["std7"] = values.std7.astype(float)
    out["std30"] = values.std30.astype(float)
    out["trend7"] = log_ref - values.lag6.astype(float)
    age = market.gate_closure_time_utc.to_numpy() - pd.to_datetime(values.ref_available_at, utc=True).to_numpy()
    out["info_age_days"] = pd.to_timedelta(age).total_seconds() / 86400
    out["log_n_history"] = np.log10(values.n_history.astype(float))
    out["ref_book_dispersion"] = values.book_dispersion.astype(float)
    out["ref_book_share_near_marginal"] = values.book_share_near_marginal.astype(float)
    out["ref_book_log_volume"] = values.book_log_volume.astype(float)
    out["ref_book_log_n_bids"] = values.book_log_n_bids.astype(float)

    # Calendar: known in advance, no availability constraint.
    date = pd.to_datetime(market.date)
    out["is_upwards"] = market.direction.eq("upwards").astype(float).to_numpy()
    out["is_weekly"] = market.auction_frequency.eq("weekly").astype(float).to_numpy()
    for b in BLOCKS:
        out[f"block_{b}"] = market.time_block.eq(b).astype(float).to_numpy()
    day_type = market["day_type"] if "day_type" in market else pd.Series("", index=market.index)
    for d in DAY_TYPES:
        out[f"day_{d}"] = day_type.eq(d).astype(float).to_numpy()
    holiday = market["holiday_share"] if "holiday_share" in market else pd.Series(0.0, index=market.index)
    out["holiday_share"] = holiday.fillna(0.0).astype(float).to_numpy()
    out["dow_sin"] = np.sin(2 * np.pi * date.dt.day_of_week / 7).to_numpy()
    out["dow_cos"] = np.cos(2 * np.pi * date.dt.day_of_week / 7).to_numpy()
    out["month_sin"] = np.sin(2 * np.pi * (date.dt.month - 1) / 12).to_numpy()
    out["month_cos"] = np.cos(2 * np.pi * (date.dt.month - 1) / 12).to_numpy()

    # Cross-series: other direction (same frequency/block), weekly price per block,
    # and the mean of the latest published sitting of the same direction/frequency.
    other = h[["available_at", "auction_id", *SERIES, "log_mp"]].copy()
    other["direction"] = other.direction.map({"upwards": "downwards", "downwards": "upwards"})
    out["other_direction_vs_ref"] = _asof(market, other, SERIES, ["log_mp"])[:, 0].astype(float) - log_ref
    weekly = h.loc[h.auction_frequency.eq("weekly"), ["available_at", "auction_id", "direction", "log_mp"]]
    weekly_log = _asof(market, weekly, ["direction"], ["log_mp"])[:, 0].astype(float) - np.log10(BLOCKS_PER_WEEK)
    out["weekly_per_block_vs_ref"] = np.where(out.is_weekly.eq(1), 0.0, weekly_log - log_ref)
    sitting = (h.groupby(["direction", "auction_frequency", "available_at"], as_index=False)
                .log_mp.mean())
    out["last_sitting_vs_ref"] = _asof(market, sitting, ["direction", "auction_frequency"],
                                       ["log_mp"])[:, 0].astype(float) - log_ref

    # Weekly decision: is the daily market currently paying more or less per block
    # than the weekly reference? (mean log price of the last published daily sitting)
    daily_sitting = sitting.loc[sitting.auction_frequency.eq("daily"), ["direction", "available_at", "log_mp"]]
    daily_level = _asof(market, daily_sitting, ["direction"], ["log_mp"])[:, 0].astype(float)
    weekly_rows = out.is_weekly.eq(1).to_numpy()
    known = weekly_rows & np.isfinite(daily_level)
    out["has_daily_history"] = known.astype(float)
    out["daily_level_vs_weekly_ref"] = np.where(known, daily_level - (log_ref - np.log10(BLOCKS_PER_WEEK)), 0.0)

    # Comparator input: empirical best markup from past (available) price ratios.
    ratio = pd.Series(market.marginal_price.to_numpy() / out.ref_price.to_numpy(), index=market.auction_id)
    h["ratio"] = h.auction_id.map(ratio)
    best = np.empty(len(h))
    for _, idx in h.groupby(SERIES, sort=False).indices.items():
        r = h.ratio.to_numpy()[idx]
        for k, i in enumerate(idx):
            best[i] = empirical_best_markup(r[max(0, k + 1 - window):k + 1], markups)
    h["best_markup"] = best
    out["empirical_best_markup"] = _asof(market, h[["available_at", "auction_id", *SERIES, "best_markup"]],
                                         SERIES, ["best_markup"])[:, 0].astype(float)

    # Missing history -> neutral 0 (has_history flags it); context columns stay NaN.
    family_columns = [c for fam in ("price", "book", "calendar", "cross", "weekly") for c in FEATURE_FAMILIES[fam]]
    out[family_columns] = out[family_columns].astype(float).fillna(0.0)
    return out
