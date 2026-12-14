from collections import defaultdict
from dataclasses import dataclass

import numpy as np
import pandas as pd

from .features import FEATURE_FAMILIES
from .market import accepted_volume, revenue

AGENT_FEATURES = FEATURE_FAMILIES["agent"]
NEUTRAL_SHARE = 0.5  # prior used before any own outcome is revealed


@dataclass
class Commitment:
    start: int          # delivery start, local wall-clock ns
    end: int            # delivery end (exclusive)
    offered_mw: float   # reserved until the outcome is revealed
    accepted_mw: float  # committed afterwards
    reveal_at: int      # UTC ns

    def mw(self, now):
        return self.offered_mw if now < self.reveal_at else self.accepted_mw


class CapacityLedger:
    """Prevents selling the same MW twice on overlapping delivery periods."""

    def __init__(self, capacity_mw):
        self.capacity = dict(capacity_mw)
        self.commitments = defaultdict(list)

    def committed(self, pool, start, end, now):
        """Maximum MW committed at any instant of [start, end)."""
        active = [c for c in self.commitments[pool] if c.start < end and c.end > start and c.mw(now) > 0]
        if not active:
            return 0.0
        points = {start} | {c.start for c in active if c.start > start}
        return max(sum(c.mw(now) for c in active if c.start <= p < c.end) for p in points)

    def available(self, pool, start, end, now):
        return max(0.0, self.capacity[pool] - self.committed(pool, start, end, now))

    def add(self, pool, commitment):
        self.commitments[pool].append(commitment)

    def prune(self, before):
        """Forget commitments whose delivery ended before `before` (no future overlap)."""
        for pool in self.commitments:
            self.commitments[pool] = [c for c in self.commitments[pool] if c.end > before]


@dataclass
class Observation:
    index: int
    x: np.ndarray            # feature vector (unscaled), order = feature_columns
    ref_price: float         # last available marginal price of the series (NaN if none)
    available_mw: float      # MW we may offer
    empirical_best_markup: float
    frequency: str = "daily"
    direction: str = ""
    week_start: object = None   # Monday of the delivery week (groups weekly and daily auctions)


@dataclass
class StepResult:
    index: int
    bid_price: float
    offered_mw: float
    accepted_mw: float
    revenue_chf: float
    reveal_at: int


class BiddingEnv:
    def __init__(self, market, features, feature_columns, *, capacity_mw, bid_volume_mw,
                 min_bid_mw, rule="displacement", ties="favourable", shared_up_down=False):
        if len(market) != len(features) or not (market.auction_id.to_numpy() == features.auction_id.to_numpy()).all():
            raise ValueError("market and features must be aligned row by row.")
        closure = market.gate_closure_time_utc
        if not closure.is_monotonic_increasing:
            raise ValueError("market must be sorted by gate closure.")
        self.market = market.reset_index(drop=True)
        self.feature_columns = list(feature_columns)
        static = [c for c in self.feature_columns if c not in AGENT_FEATURES]
        self.static_index = [self.feature_columns.index(c) for c in static]
        self.agent_index = {c: self.feature_columns.index(c) for c in AGENT_FEATURES if c in self.feature_columns}
        self.static = features[static].to_numpy(float)
        self.ref_price = features.ref_price.to_numpy(float)
        self.best_markup = features.empirical_best_markup.to_numpy(float)
        self.closure = closure.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]").astype(np.int64)
        self.reveal = self.market.available_at.dt.tz_convert("UTC").dt.tz_localize(None).to_numpy("datetime64[ns]").astype(np.int64)
        self.start = self.market.delivery_start.to_numpy("datetime64[ns]").astype(np.int64)
        self.end = self.market.delivery_end.to_numpy("datetime64[ns]").astype(np.int64)
        self.direction = self.market.direction.to_numpy()
        self.frequency = self.market.auction_frequency.to_numpy()
        dates = pd.to_datetime(self.market.date)
        self.week_start = (dates - pd.to_timedelta(dates.dt.day_of_week, unit="D")).to_numpy()
        self.series = (self.market.direction + "|" + self.market.auction_frequency + "|" + self.market.time_block).to_numpy()
        self.books = list(zip(self.market.book_prices, self.market.book_volumes))
        self.shared = shared_up_down
        if shared_up_down:
            capacity_mw = {"shared": capacity_mw["upwards"]}
        self.capacity_mw = capacity_mw
        self.bid_volume_mw, self.min_bid_mw = bid_volume_mw, min_bid_mw
        self.rule, self.ties = rule, ties
        self.reset()

    def __len__(self):
        return len(self.market)

    def reset(self):
        self.t = 0
        self.ledger = CapacityLedger(self.capacity_mw)
        self.own_outcomes = defaultdict(list)  # series -> [(reveal_at, accepted share)]
        return None if self.done else self.observe()

    @property
    def done(self):
        return self.t >= len(self.market)

    def _pool(self, i):
        return "shared" if self.shared else self.direction[i]

    def observe(self):
        i, now = self.t, self.closure[self.t]
        available = self.ledger.available(self._pool(i), self.start[i], self.end[i], now)
        x = np.empty(len(self.feature_columns))
        x[self.static_index] = self.static[i]
        if self.agent_index:
            revealed = [share for at, share in self.own_outcomes[self.series[i]] if at <= now]
            values = {
                "agent_last_accepted_share": revealed[-1] if revealed else NEUTRAL_SHARE,
                "agent_accept_rate10": float(np.mean(revealed[-10:])) if revealed else NEUTRAL_SHARE,
                "agent_capacity_share": available / self.capacity_mw[self._pool(i)],
            }
            for name, j in self.agent_index.items():
                x[j] = values[name]
        return Observation(i, x, self.ref_price[i], available, self.best_markup[i],
                           self.frequency[i], self.direction[i], self.week_start[i])

    def step(self, bid_price, volume_mw=None):
        """Submit a bid at `bid_price` CHF/MW (None or NaN = no bid) and advance.
        `volume_mw` defaults to the configured bid volume; it is capped by free capacity."""
        if self.done:
            raise RuntimeError("Episode finished; call reset().")
        i, now = self.t, self.closure[self.t]
        pool = self._pool(i)
        available = self.ledger.available(pool, self.start[i], self.end[i], now)
        offered = min(self.bid_volume_mw if volume_mw is None else volume_mw, available)
        if bid_price is None or not np.isfinite(bid_price) or bid_price <= 0 or offered < self.min_bid_mw:
            bid_price, offered = np.nan, 0.0
        accepted = accepted_volume(bid_price, offered, *self.books[i], self.rule, self.ties) if offered else 0.0
        if offered:
            self.ledger.add(pool, Commitment(self.start[i], self.end[i], offered, accepted, self.reveal[i]))
            self.own_outcomes[self.series[i]].append((self.reveal[i], accepted / offered))
        result = StepResult(i, bid_price, offered, accepted, revenue(bid_price, accepted), self.reveal[i])
        self.t += 1
        if self.t % 24 == 0:
            self.ledger.prune(now)  # deliveries always start after closure
        return result
