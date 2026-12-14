import numpy as np
import pandas as pd

from src.baseline import PersistenceBaseline


def test_result_is_used_only_two_hours_after_closure(auction):
    history = [
        auction("old", "2025-01-01T08:00Z", 5),
        auction("recent", "2025-01-01T10:00Z", 7),   # available at 12:00
        auction("target", "2025-01-01T11:59Z", 99),
        auction("later", "2025-01-01T12:00Z", 99),
    ]
    model = PersistenceBaseline().fit(pd.DataFrame(history))
    predictions = model.predict_with_references(model.auctions).set_index("auction_id")
    assert predictions.loc["target", "reference_auction_id"] == "old"
    assert predictions.loc["later", "reference_auction_id"] == "recent"


def test_simultaneous_closures_do_not_see_each_other(auction):
    rows = [auction("first", "2025-01-01T10:00Z", 5),
            auction("second", "2025-01-01T10:00Z", 9)]
    model = PersistenceBaseline().fit(pd.DataFrame(rows))
    predictions = model.predict_with_references(model.auctions)
    assert predictions.missing_reference.all()
    assert np.isnan(predictions.marginal_price_pred).all()


def test_series_are_not_mixed(auction):
    rows = [auction("up", "2025-01-01T10:00Z", 5, direction="upwards"),
            auction("down", "2025-01-02T10:00Z", 50, direction="downwards"),
            auction("weekly", "2025-01-02T11:00Z", 500, frequency="weekly"),
            auction("up_target", "2025-01-03T10:00Z", 1, direction="upwards")]
    model = PersistenceBaseline().fit(pd.DataFrame(rows))
    predictions = model.predict_with_references(model.auctions).set_index("auction_id")
    assert predictions.loc["up_target", "reference_auction_id"] == "up"
    assert predictions.loc["up_target", "marginal_price_pred"] == 5
