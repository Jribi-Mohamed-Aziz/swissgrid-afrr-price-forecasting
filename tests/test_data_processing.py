"""Data-processing tests with small, known answers."""

import numpy as np
import pandas as pd
import pytest

from src.data_processing import build_targets, inspect_data, validate_targets


def test_maximum_accepted_bid_and_scope(auction):
    row = auction("a", "2025-01-01T10:00Z")
    bids = pd.DataFrame([
        {**row, "accepted": True, "power_price": 10},
        {**row, "accepted": True, "power_price": 40},
        {**row, "accepted": False, "power_price": 900},
        {**row, "auction_id": "anticipated_flag", "accepted": True, "power_price": 99, "is_anticipated": True},
        {**row, "auction_id": "anticipated_frequency", "accepted": True, "power_price": 99, "auction_frequency": "weekly_anticipated"},
        {**row, "auction_id": "other_product", "accepted": True, "power_price": 99, "auction_type": "mFRR"},
    ])
    targets = build_targets(bids)
    assert targets.auction_id.tolist() == ["a"]
    assert targets.marginal_price.tolist() == [40]


@pytest.mark.parametrize("field,value", [
    ("direction", "downwards"), ("date", "2025-01-06"), ("time_block", "12_16"),
    ("gate_closure_time_utc", "2025-01-01T11:00Z"), ("is_anticipated", True),
])
def test_conflicting_metadata_is_rejected(auction, field, value):
    row = {**auction("a", "2025-01-01T10:00Z"), "accepted": True, "power_price": 10}
    with pytest.raises(ValueError, match="Inconsistent metadata"):
        build_targets(pd.DataFrame([row, {**row, field: value}]))


@pytest.mark.parametrize("price", [None, "bad", np.inf, True])
def test_unknown_accepted_price_does_not_get_skipped(auction, price):
    row = {**auction("a", "2025-01-01T10:00Z"), "accepted": True}
    with pytest.raises(ValueError, match="accepted power_price"):
        build_targets(pd.DataFrame([{**row, "power_price": 10}, {**row, "power_price": price}]))


def test_no_accepted_bids_is_reported(auction):
    row = {**auction("a", "2025-01-01T10:00Z"), "accepted": False, "power_price": 10}
    with pytest.raises(ValueError, match="no accepted bids"):
        build_targets(pd.DataFrame([row]))


@pytest.mark.parametrize("field,value", [
    ("date", None), ("date", "bad"), ("date", "2025-01-01T12:00"),
    ("gate_closure_time_utc", None), ("gate_closure_time_utc", "bad"),
    ("gate_closure_time_utc", "2025-01-01T10:00"), ("gate_closure_time_utc", 1234),
    ("time_block", "00_12"), ("direction", "unknown"),
    ("is_anticipated", "False"), ("marginal_price", np.nan), ("marginal_price", True),
])
def test_invalid_targets_fail_clearly(auction, field, value):
    row = {**auction("a", "2025-01-01T10:00Z"), field: value}
    with pytest.raises(ValueError):
        validate_targets(pd.DataFrame([row]))


def test_duplicate_target_ids_fail(auction):
    row = auction("a", "2025-01-01T10:00Z")
    with pytest.raises(ValueError, match="Duplicate"):
        validate_targets(pd.DataFrame([row, row]))


def test_weekly_empty_blocks_offsets_and_nonpositive_prices(auction):
    rows = [auction("a", "2025-01-01T11:00+01:00", 0, frequency="weekly", direction="down"),
            auction("b", "2025-01-02T10:00Z", -1, frequency="weekly")]
    rows[0]["time_block"] = None
    targets = validate_targets(pd.DataFrame(rows))
    assert targets.time_block.tolist() == ["", ""]
    assert targets.direction.iloc[0] == "downwards"
    assert targets.gate_closure_time_utc.iloc[0] == pd.Timestamp("2025-01-01T10:00Z")
    assert targets.marginal_price.tolist() == [0, -1]  # no silent clipping


def test_input_frames_unchanged_and_inspection_useful(offers):
    before = offers.copy(deep=True)
    targets = build_targets(offers)
    pd.testing.assert_frame_equal(offers, before)
    assert len(targets) == 13
    report = inspect_data(offers, "power_price")
    assert report["repeated_auction_id_rows"] > 0
    assert report["price_quality"]["missing"] == 0


def test_wrong_price_units_rejected(offers):
    offers.loc[0, "power_price_unit"] = "EUR/MWh"
    with pytest.raises(ValueError, match="CHF/MW"):
        build_targets(offers)
