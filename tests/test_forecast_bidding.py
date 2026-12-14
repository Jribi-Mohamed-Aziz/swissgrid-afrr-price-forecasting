import numpy as np
import pandas as pd
import pytest

from src.bidding.market import accepted_volume, build_market
from src.forecast_bidding import RL_AGENT, daily_table, run, simulate
from test_bidding import synthetic_offers


def rl_config():
    return {"name": "test", "split": {"validation_start": "2026-02-01", "test_start": "2026-03-01", "test_end": None},
            "supplier": {"bid_volume_mw": 5}, "simulator": {"rule": "displacement", "ties": "favourable"},
            "markups": [0.7, 1.0]}


@pytest.fixture(scope="module")
def setup():
    offers = synthetic_offers(days=80, start="2026-01-01", seed=3)
    market = build_market(offers)
    daily = market[market.auction_frequency.eq("daily")]
    last = daily.marginal_price.to_numpy() * 1.1          # any positive "forecasts" will do
    forecasts = pd.concat([
        pd.DataFrame({"auction_id": daily.auction_id, "model": "previous_price_baseline", "marginal_price_pred": last}),
        pd.DataFrame({"auction_id": daily.auction_id, "model": "gbm_quantile", "marginal_price_pred": last * 0.9,
                      "marginal_price_p10": last * 0.7})])
    return offers, market, forecasts


def test_simulate_matches_the_acceptance_rule(setup):
    _, market, forecasts = setup
    table = daily_table(market, forecasts)
    d = simulate(table, "p50", 0.8, 5, "displacement", "favourable")
    for r, row in zip(d.itertuples(), table.itertuples()):
        expected = accepted_volume(0.8 * row.p50, 5, row.book_prices, row.book_volumes)
        assert r.accepted_mw == expected
        assert r.revenue_chf == pytest.approx(0.8 * row.p50 * expected)


def test_run_chooses_on_validation_and_needs_full_rl_coverage(setup, tmp_path):
    offers, market, forecasts = setup
    table = daily_table(market, forecasts)
    test = table[pd.to_datetime(table.date) >= "2026-03-01"]
    rl = simulate(test, "last", 0.7, 5, "displacement", "favourable").assign(policy=RL_AGENT, seed=0)
    summary, comparisons = run(rl_config(), forecasts, offers, rl, tmp_path / "a", verbose=False)
    assert RL_AGENT in set(summary.policy) and len(comparisons) >= 2
    with pytest.raises(ValueError):
        run(rl_config(), forecasts, offers, rl.iloc[:-1], tmp_path / "b", verbose=False)
