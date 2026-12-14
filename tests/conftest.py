import pandas as pd
import pytest


@pytest.fixture
def auction():
    """Return a factory for valid auction targets with overridable series/prices."""
    def make_auction(auction_id, gate_closure_time_utc, marginal_price=10,
                     *, frequency="daily", direction="upwards", date=None):
        # Default delivery date: the day after the gate closure.
        if date is None:
            date = (pd.Timestamp(gate_closure_time_utc) + pd.Timedelta(days=1)).date().isoformat()
        return {
            "auction_id": auction_id,
            "date": date,
            "gate_closure_time_utc": gate_closure_time_utc,
            "direction": direction,
            "auction_frequency": frequency,
            "time_block": "00_04" if frequency == "daily" else "",
            "auction_type": "aFRR",
            "is_anticipated": False,
            "marginal_price": marginal_price,
        }

    return make_auction


@pytest.fixture
def offers(auction):
    """Thirteen regular auctions, each with two accepted bids and one rejected bid."""
    rows = []
    closures = pd.date_range("2025-01-01T10:00:00Z", periods=13, freq="D")
    for index, closure in enumerate(closures):
        row = auction(f"auction_{index:02d}", closure)
        row.pop("marginal_price")
        row["power_price_unit"] = "CHF/MW"
        rows.extend([
            {**row, "accepted": True, "power_price": 10 + index},
            {**row, "accepted": True, "power_price": 20 + index},
            {**row, "accepted": False, "power_price": 900},
        ])
    return pd.DataFrame(rows)
