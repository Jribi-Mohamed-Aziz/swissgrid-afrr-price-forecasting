import numpy as np
import pandas as pd
import pytest

from src import analysis
from test_bidding import synthetic_daily_and_weekly_offers

# Some synthetic groups have constant prices, so a few Spearman correlations are undefined (NaN) by design.
pytestmark = pytest.mark.filterwarnings("ignore:An input array is constant")


@pytest.fixture(scope="module")
def offers():
    return synthetic_daily_and_weekly_offers(weeks=6)


@pytest.fixture(scope="module")
def auctions(offers):
    return analysis.auction_table(offers)


def test_auction_table_has_one_row_per_auction(offers, auctions):
    assert auctions.auction_id.is_unique
    assert len(auctions) == offers.auction_id.nunique()
    assert set(auctions.segment) <= set(analysis.SEGMENTS)
    assert (auctions.price_iqr >= 0).all()
    assert auctions.loc[auctions.n_offers.eq(1), "price_iqr"].eq(0).all()


def test_segment_summary_counts(auctions):
    summary = analysis.segment_summary(auctions)
    assert list(summary.index) == analysis.SEGMENTS
    assert summary.auctions.sum() == len(auctions)
    assert summary.single_offer_share.between(0, 1).all()


def test_previous_auction_stays_in_the_same_series(auctions):
    ordered = analysis.with_previous_auction(auctions)
    for _, series in ordered.groupby(["direction", "auction_frequency", "time_block"]):
        series = series.sort_values("gate_closure_time_utc")
        assert np.isnan(series.previous_price.iloc[0])
        np.testing.assert_allclose(series.previous_price.iloc[1:], series.marginal_price.iloc[:-1])
    valid = ordered.dropna(subset=["previous_price"])
    np.testing.assert_allclose(10 ** valid.log10_change * valid.previous_price, valid.marginal_price)


def test_tables_have_expected_shapes(auctions):
    assert analysis.persistence(auctions).index.tolist() == analysis.SEGMENTS
    assert analysis.spearman_table(auctions).shape == (5, 4)
    pairs, correlation = analysis.direction_pairs(auctions)
    assert set(correlation.index) == {"daily", "weekly"}
    assert {"upwards", "downwards"} <= set(pairs.columns)
    effect = analysis.book_shape_effect(auctions)
    assert effect.auctions.sum() == analysis.with_previous_auction(auctions).previous_price.notna().sum()
    assert list(analysis.weekly_monthly_prices(auctions, "upwards").columns) == list(range(1, 13))


def test_data_caveats(offers):
    caveats = analysis.data_caveats(offers)
    assert caveats["aFRR bid rows (all auctions)"] == len(offers)
    assert caveats["regular auctions"] == offers.auction_id.nunique()
    assert not caveats["supplier identifier available"]
    duplicated = pd.concat([offers, offers.iloc[[0]]], ignore_index=True)
    assert analysis.data_caveats(duplicated)["exactly identical rows (all aFRR rows)"] == caveats[
        "exactly identical rows (all aFRR rows)"] + 1
