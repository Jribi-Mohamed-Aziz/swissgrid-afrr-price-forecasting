import numpy as np
import pandas as pd
import pytest

from src.bidding.environment import BiddingEnv, CapacityLedger, Commitment
from src.bidding.experiment import period_mask, run_episode, run_experiment
from src.bidding.features import FEATURE_FAMILIES, build_features
from src.bidding.market import accepted_volume, build_market, revenue
from src.bidding.policies import FixedMarkup

BLOCKS = ["00_04", "04_08", "08_12", "12_16", "16_20", "20_24"]


def synthetic_offers(days=40, start="2026-01-01", seed=0, weekly=False):
    """Daily auctions (both directions, six blocks), three accepted bids each.
    Gate closure: two days before delivery at 12:30 UTC (whole day in one sitting)."""
    rng = np.random.default_rng(seed)
    rows = []
    for day in pd.date_range(start, periods=days, freq="D"):
        closure = (day - pd.Timedelta(days=2) + pd.Timedelta(hours=12, minutes=30)).tz_localize("UTC")
        for direction in ["upwards", "downwards"]:
            for block in BLOCKS:
                level = 10 * np.exp(rng.normal(0, 0.3))
                for price, volume in [(level * 0.5, 10), (level * 0.8, 10), (level, 5)]:
                    rows.append({
                        "auction_id": f"SRL_{day:%y_%m_%d}_{block}_{direction[:2]}", "date": day,
                        "direction": direction, "auction_frequency": "daily", "is_anticipated": False,
                        "time_block": block, "gate_closure_time_utc": closure, "auction_type": "aFRR",
                        "day_type": "workday" if day.day_of_week < 5 else "saturday", "holiday_share": 0.0,
                        "offered_volume": volume, "awarded_volume": volume, "power_price": round(price, 2),
                        "power_price_unit": "CHF/MW", "accepted": True,
                    })
    return pd.DataFrame(rows)


# ---------- acceptance rules and revenue ----------

BOOK = (np.array([2.0, 5.0, 10.0, 10.0]), np.array([20.0, 10.0, 3.0, 2.0]))  # demand 35 MW, marginal 10


def synthetic_daily_and_weekly_offers(weeks=12, start="2026-01-05", seed=1):
    """Daily auctions (synthetic_offers) plus one weekly auction per direction and week,
    closing the Tuesday before the delivery week, as on the real market."""
    days = synthetic_offers(days=7 * weeks, start=start, seed=seed)
    rng = np.random.default_rng(seed)
    rows = []
    for monday in pd.date_range(start, periods=weeks, freq="7D"):
        closure = (monday - pd.Timedelta(days=6) + pd.Timedelta(hours=12)).tz_localize("UTC")
        for direction in ["upwards", "downwards"]:
            level = 300 * np.exp(rng.normal(0, 0.2))
            for price, volume in [(level * 0.6, 100), (level * 0.9, 100), (level, 50)]:
                rows.append({**days.iloc[0].to_dict(),
                             "auction_id": f"SRL_{monday:%y}_KW{monday.isocalendar().week:02d}_{direction[:2]}",
                             "date": monday, "direction": direction, "auction_frequency": "weekly",
                             "time_block": "", "gate_closure_time_utc": closure, "day_type": "week",
                             "offered_volume": volume, "awarded_volume": volume, "power_price": round(price, 2)})
    return pd.concat([days, pd.DataFrame(rows)], ignore_index=True)


@pytest.mark.parametrize("price,expected", [(9.99, 5.0), (10.0, 5.0), (10.01, 0.0)])
def test_price_taker_rule(price, expected):
    assert accepted_volume(price, 5, *BOOK, rule="price_taker", ties="favourable") == expected


def test_price_taker_unfavourable_tie_is_rejected():
    assert accepted_volume(10.0, 5, *BOOK, rule="price_taker", ties="unfavourable") == 0.0


def test_displacement_partial_and_full_acceptance():
    # Cheaper than 5 CHF: only the 20 MW at 2 CHF rank before us -> 15 MW free, our 5 MW fit.
    assert accepted_volume(4.0, 5, *BOOK) == 5.0
    # At 9 CHF, 30 MW rank before us -> only 5 MW of the 35 MW demand remain.
    assert accepted_volume(9.0, 8, *BOOK) == 5.0
    # At the marginal price: favourable ties put us before the 5 MW at 10 CHF.
    assert accepted_volume(10.0, 8, *BOOK, ties="favourable") == 5.0
    assert accepted_volume(10.0, 8, *BOOK, ties="unfavourable") == 0.0
    assert accepted_volume(11.0, 8, *BOOK) == 0.0


def test_displacement_never_exceeds_price_taker():
    for price in np.linspace(0.5, 12, 40):
        for volume in [1, 5, 50]:
            assert accepted_volume(price, volume, *BOOK) <= accepted_volume(price, volume, *BOOK, rule="price_taker")


def test_revenue_is_pay_as_bid_without_duration_factor():
    assert revenue(12.5, 4.0) == 50.0      # CHF/MW for the whole product x MW
    assert revenue(12.5, 0.0) == 0.0


def test_identical_bid_rows_are_kept():
    offers = synthetic_offers(days=1)
    duplicate = offers.iloc[[0]]
    market = build_market(pd.concat([offers, duplicate], ignore_index=True))
    row = market.set_index("auction_id").loc[offers.auction_id.iloc[0]]
    assert len(row.book_prices) == 4 and row.book_volume_mw == 35


# ---------- leakage ----------

def test_features_ignore_results_not_yet_published():
    offers = synthetic_offers(days=20)
    market = build_market(offers)
    features = build_features(market, [0.8, 1.0, 1.2])
    target = market.iloc[len(market) // 2]
    # Change every result NOT available at the target's closure (including the target
    # and its own sitting): the target's observation must not move.
    hidden = market.auction_id[market.available_at > target.gate_closure_time_utc]
    changed = offers.copy()
    changed.loc[changed.auction_id.isin(hidden), "power_price"] *= 7
    changed.loc[changed.auction_id.isin(hidden), "awarded_volume"] += 3
    features2 = build_features(build_market(changed), [0.8, 1.0, 1.2])
    a = features.set_index("auction_id").loc[target.auction_id].drop("ref_auction_id")
    b = features2.set_index("auction_id").loc[target.auction_id].drop("ref_auction_id")
    pd.testing.assert_series_equal(a.astype(float), b.astype(float))


def test_same_sitting_auctions_do_not_see_each_other():
    market = build_market(synthetic_offers(days=5))
    features = build_features(market).set_index("auction_id")
    first_sitting = market.gate_closure_time_utc == market.gate_closure_time_utc.min()
    assert features.loc[market.auction_id[first_sitting], "ref_price"].isna().all()


# ---------- capacity ----------

def test_overlapping_commitments_cannot_exceed_capacity():
    hour = 3_600 * 10**9
    ledger = CapacityLedger({"upwards": 10})
    week = Commitment(0, 168 * hour, offered_mw=6, accepted_mw=6, reveal_at=0)
    ledger.add("upwards", week)
    assert ledger.available("upwards", 8 * hour, 12 * hour, now=1) == 4
    ledger.add("upwards", Commitment(8 * hour, 12 * hour, 4, 4, 0))
    assert ledger.available("upwards", 8 * hour, 12 * hour, now=1) == 0
    # A different block of the same week only conflicts with the weekly commitment.
    assert ledger.available("upwards", 12 * hour, 16 * hour, now=1) == 4
    # The weekly product overlaps both: worst instant counts, not the sum of blocks.
    assert ledger.available("upwards", 0, 168 * hour, now=1) == 0


def test_pending_offer_reserved_until_revealed_then_released_if_rejected():
    ledger = CapacityLedger({"upwards": 5})
    ledger.add("upwards", Commitment(0, 10, offered_mw=5, accepted_mw=0, reveal_at=100))
    assert ledger.available("upwards", 0, 10, now=99) == 0
    assert ledger.available("upwards", 0, 10, now=100) == 5


def test_environment_does_not_sell_capacity_twice():
    offers = synthetic_offers(days=3)
    weekly = offers.groupby("direction").head(1).copy()  # one weekly auction over the same days
    weekly["auction_id"] = "SRL_26_KW01_" + weekly.direction.str[:2]
    weekly["auction_frequency"], weekly["time_block"], weekly["day_type"] = "weekly", "", "week"
    weekly["date"] = pd.Timestamp("2025-12-29")  # Monday covering 1-3 January 2026
    weekly["gate_closure_time_utc"] = pd.Timestamp("2025-12-23T12:00Z")
    weekly["power_price"] = 1000.0
    market = build_market(pd.concat([offers, weekly], ignore_index=True))
    features = build_features(market)
    columns = FEATURE_FAMILIES["price"]
    env = BiddingEnv(market, features, columns, capacity_mw={"upwards": 5, "downwards": 5},
                     bid_volume_mw=5, min_bid_mw=1)
    # Bid at a very low price everywhere: the weekly bid wins, daily blocks of that week
    # must then be impossible (capacity fully committed).
    env.reset()
    results = []
    while not env.done:
        results.append(env.step(0.01))
    decided = market.assign(offered=[r.offered_mw for r in results])
    assert decided.loc[decided.auction_frequency.eq("weekly"), "offered"].eq(5).all()
    assert decided.loc[decided.auction_frequency.eq("daily"), "offered"].eq(0).all()


def test_own_outcome_revealed_only_after_publication_delay():
    market = build_market(synthetic_offers(days=4))
    features = build_features(market)
    env = BiddingEnv(market, features, FEATURE_FAMILIES["agent"], capacity_mw={"upwards": 5, "downwards": 5},
                     bid_volume_mw=5, min_bid_mw=5)
    obs = env.reset()
    sitting = env.closure[0]
    while env.closure[env.t] == sitting:  # whole first sitting is rejected
        env.step(1e9)
    # Next sitting is one day later (> 2 h): the rejections are now known.
    obs = env.observe()
    assert obs.x[0] == 0.0
    env2 = BiddingEnv(market, features, FEATURE_FAMILIES["agent"], capacity_mw={"upwards": 5, "downwards": 5},
                      bid_volume_mw=5, min_bid_mw=5)
    env2.reset()
    env2.step(1e9)
    assert env2.observe().x[0] == 0.5  # same sitting: outcome not yet revealed -> neutral prior


# ---------- splits and end-to-end ----------

def small_config():
    return {
        "name": "test", "products": ["daily"], "offers_path": None,
        "split": {"train_start": "2026-01-03", "validation_start": "2026-02-01",
                  "test_start": "2026-02-15", "test_end": None},
        "supplier": {"capacity_mw": {"upwards": 5, "downwards": 5}, "bid_volume_mw": 5,
                     "min_bid_mw": 5, "shared_up_down": False},
        "simulator": {"rule": "displacement", "ties": "favourable"},
        "markups": [0.8, 1.0, 1.2], "empirical_window": 20,
        "agent": {"learning_rate": 0.02, "l2": 1e-4, "epsilon_start": 0.3, "epsilon_end": 0.0, "epochs": 2},
        "seeds": [0, 1],
        "feature_sets": {"A": ["price"], "B": ["price", "agent"]},
        "sensitivity": [{"rule": "price_taker", "ties": "favourable"}],
    }


def test_periods_are_disjoint_and_chronological():
    market = build_market(synthetic_offers(days=60))
    split = small_config()["split"]
    train = period_mask(market, split["train_start"], split["validation_start"])
    valid = period_mask(market, split["validation_start"], split["test_start"])
    test = period_mask(market, split["test_start"], None)
    assert not (train & valid).any() and not (valid & test).any() and not (train & test).any()
    dates = pd.to_datetime(market.date)
    assert dates[train].max() < dates[valid].min() <= dates[valid].max() < dates[test].min()


def test_last_price_strategy_bids_the_baseline_forecast():
    market = build_market(synthetic_offers(days=5))
    features = build_features(market)
    env = BiddingEnv(market, features, FEATURE_FAMILIES["price"], capacity_mw={"upwards": 5, "downwards": 5},
                     bid_volume_mw=5, min_bid_mw=5)
    decisions = run_episode(env, FixedMarkup(1.0))
    np.testing.assert_allclose(decisions.bid_price, features.ref_price)


def test_small_end_to_end_run_is_reproducible(tmp_path):
    offers = synthetic_offers(days=60)
    first = run_experiment(small_config(), tmp_path / "a", offers=offers, verbose=False)
    second = run_experiment(small_config(), tmp_path / "b", offers=offers, verbose=False)
    pd.testing.assert_frame_equal(first, second)
    assert {"linear_q_agent", "last_price", "hindsight_oracle"} <= set(first.policy)
    oracle = first.loc[first.policy.eq("hindsight_oracle"), "revenue_chf"].iloc[0]
    assert (first.revenue_chf <= oracle + 1e-9).all()
    for name in ["test_decisions.parquet", "validation_summary.csv", "test_sensitivity.csv", "report.json"]:
        assert (tmp_path / "a" / name).exists()
    with pytest.raises(FileExistsError):
        run_experiment(small_config(), tmp_path / "a", offers=offers, verbose=False)


# ---------- training improvements and uncertainty ----------

def _agent(**kwargs):
    from src.bidding.policies import LinearQAgent

    class Identity:
        def __call__(self, x):
            return x
    return LinearQAgent([0.8, 1.0], 2, Identity(), **kwargs)


def test_learning_rate_schedule_and_constant_default():
    agent = _agent(learning_rate=0.1, lr_end_ratio=0.1)
    agent.set_progress(0.0)
    assert agent.lr == pytest.approx(0.1)
    agent.set_progress(1.0)
    assert agent.lr == pytest.approx(0.01)
    constant = _agent(learning_rate=0.1)
    constant.set_progress(1.0)
    assert constant.lr == pytest.approx(0.1)


def test_weighted_update_scales_the_correction():
    phi = np.array([1.0, 0.5, -1.0])
    single, double = _agent(learning_rate=0.1, l2=0.0), _agent(learning_rate=0.1, l2=0.0)
    single.update(phi, 0, 1.0, weight=1.0)
    double.update(phi, 0, 1.0, weight=2.0)
    np.testing.assert_allclose(double.weights[0], 2 * single.weights[0])


def test_sample_weight_none_and_clipped_chf_at_stake():
    assert _agent().sample_weight(1e6) == 1.0
    weighted = _agent(reward_weighting="chf_at_stake", weight_scale=10.0, weight_clip=5.0)
    assert weighted.sample_weight(20.0) == 2.0
    assert weighted.sample_weight(1e6) == 5.0
    with pytest.raises(ValueError):
        _agent(reward_weighting="unknown")


def test_weekly_bootstrap_known_answers():
    from src.bidding.experiment import weekly_bootstrap
    dates = pd.date_range("2026-01-05", periods=28, freq="D")
    base = pd.DataFrame({"auction_id": [f"a{i}" for i in range(28)], "date": dates,
                         "revenue_chf": np.arange(28, dtype=float)})
    same = pd.concat([base.assign(policy="A"), base.assign(policy="B")])
    result = weekly_bootstrap(same, "A", "B")
    assert result["n_weeks"] == 4 and result["difference_chf"] == 0
    assert result["ci95_low_chf"] == result["ci95_high_chf"] == 0
    shifted = pd.concat([base.assign(policy="A", revenue_chf=base.revenue_chf + 1), base.assign(policy="B")])
    result = weekly_bootstrap(shifted, "A", "B")
    assert result["difference_chf"] == 28 and result["ci95_low_chf"] == 28  # every week exactly +7
    assert result["share_resamples_a_better"] == 1.0


def test_search_and_epoch_selection_end_to_end(tmp_path):
    import json
    config = small_config()
    config["agent"].update({"epochs": 3, "select_epochs": True, "lr_end_ratio": 0.5})
    config["search"] = {"learning_rate": [0.01, 0.03], "reward_weighting": ["none", "chf_at_stake"]}
    run_experiment(config, tmp_path / "run", offers=synthetic_offers(days=60), verbose=False)
    report = json.loads((tmp_path / "run" / "report.json").read_text())
    assert 1 <= report["chosen_epochs"] <= 3
    assert report["chosen_agent"]["reward_weighting"] in ("none", "chf_at_stake")
    curves = pd.read_csv(tmp_path / "run" / "validation_curves.csv")
    assert len(curves) == 2 * 2 * 2 * 2 * 3  # feature sets x lr x weighting x seeds x epochs
    comparisons = pd.read_csv(tmp_path / "run" / "test_comparisons.csv")
    assert (comparisons.ci95_low_chf <= comparisons.ci95_high_chf).all()
