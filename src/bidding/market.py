import numpy as np
import pandas as pd

from ..data_processing import build_targets

WEEK_HOURS = 7 * 24


def delivery_interval(frame):
    """Return local (Europe/Zurich wall-clock, naive) delivery start and end.

    Daily blocks '08_12' cover date 08:00 to 12:00; weekly products cover the
    week Monday 00:00 to next Monday 00:00. Only overlaps matter, so a naive
    local clock is sufficient (DST shifts both sides identically).
    """
    date = pd.to_datetime(frame["date"])
    daily = frame["auction_frequency"].eq("daily")
    start_hour = pd.to_numeric(frame["time_block"].str.slice(0, 2), errors="coerce")
    end_hour = pd.to_numeric(frame["time_block"].str.slice(3, 5), errors="coerce")
    start = date + pd.to_timedelta(start_hour.where(daily, 0), unit="h")
    end = date + pd.to_timedelta(end_hour.where(daily, WEEK_HOURS), unit="h")
    return start, end


def order_book_summary(prices, volumes):
    """Describe one accepted order book with scale-free numbers."""
    maximum = prices.max()
    median = np.median(prices)
    near = volumes[prices >= 0.9 * maximum].sum()
    return {
        "book_n_bids": len(prices),
        "book_volume_mw": float(volumes.sum()),
        # log10(max / median); 0 when every accepted bid has the same price.
        "book_dispersion": float(np.log10(maximum / median)) if median > 0 else 0.0,
        "book_share_near_marginal": float(near / volumes.sum()),
    }


def build_market(offers):
    """Return one row per regular aFRR auction with its accepted order book.

    Identical bid rows are KEPT: two identical rows can be two distinct offers.
    Columns ``book_prices`` / ``book_volumes`` hold numpy arrays sorted by price.
    """
    targets = build_targets(offers)  # validated, anticipated auctions removed
    bids = offers.loc[offers.auction_id.isin(targets.auction_id) & offers.accepted,
                      ["auction_id", "power_price", "awarded_volume"]]
    if (bids.awarded_volume <= 0).any() or bids.awarded_volume.isna().any():
        raise ValueError("Accepted bids must have a positive awarded volume.")
    books = {}
    for auction_id, group in bids.groupby("auction_id", observed=True, sort=False):
        order = np.argsort(group.power_price.to_numpy(), kind="stable")
        books[auction_id] = (group.power_price.to_numpy(float)[order],
                             group.awarded_volume.to_numpy(float)[order])
    market = targets.copy()
    calendar = [c for c in ("day_type", "holiday_share") if c in offers]
    if calendar:
        regular = offers.loc[offers.auction_id.isin(targets.auction_id)]
        if regular.groupby("auction_id", observed=True)[calendar].nunique(dropna=False).gt(1).any().any():
            raise ValueError("Calendar fields differ inside one auction.")
        first = regular.drop_duplicates("auction_id").set_index("auction_id")[calendar]
        market = market.join(first, on="auction_id")
    market["book_prices"] = market.auction_id.map(lambda a: books[a][0])
    market["book_volumes"] = market.auction_id.map(lambda a: books[a][1])
    summary = pd.DataFrame([order_book_summary(*books[a]) for a in market.auction_id],
                           index=market.index)
    market = pd.concat([market, summary], axis=1)
    if not np.allclose(market.book_prices.map(np.max), market.marginal_price):
        raise ValueError("Order-book maximum disagrees with the marginal price.")
    market["delivery_start"], market["delivery_end"] = delivery_interval(market)
    return market.sort_values(["gate_closure_time_utc", "auction_id"]).reset_index(drop=True)


def accepted_volume(price, volume, book_prices, book_volumes, rule="displacement", ties="favourable"):
    """MW of our bid accepted in a historical auction (see module docstring)."""
    if volume <= 0 or not np.isfinite(price):
        return 0.0
    if rule not in ("price_taker", "displacement"):
        raise ValueError(f"Unknown acceptance rule: {rule}")
    if ties not in ("favourable", "unfavourable"):
        raise ValueError(f"Unknown tie policy: {ties}")
    marginal = book_prices[-1]
    if rule == "price_taker":
        accepted = price < marginal or (price == marginal and ties == "favourable")
        return float(volume) if accepted else 0.0
    demand = book_volumes.sum()
    ahead_mask = book_prices < price if ties == "favourable" else book_prices <= price
    ahead = book_volumes[ahead_mask].sum()
    return float(np.clip(demand - ahead, 0.0, volume))


def revenue(price, accepted_mw):
    """Pay-as-bid revenue in CHF. Prices are CHF/MW for the WHOLE delivery period,
    so no duration factor is applied."""
    return float(price * accepted_mw) if accepted_mw > 0 else 0.0
