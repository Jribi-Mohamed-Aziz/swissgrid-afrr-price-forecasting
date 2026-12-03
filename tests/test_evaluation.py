"""Hand-calculated metric examples and test-period boundaries."""

import numpy as np
import pandas as pd
import pytest

from src.baseline import PersistenceBaseline
from src.evaluation import evaluate_predictions, select_test_auctions


def test_known_mae_rmse_and_overall(auction):
    model = PersistenceBaseline().fit(pd.DataFrame([
        auction("history", "2024-12-31T10:00Z", 10, date="2024-12-31"),
        auction("a", "2025-01-01T10:00Z", 100),  # log error -1
        auction("b", "2025-01-02T10:00Z", 1),    # log error +2
    ]))
    test = select_test_auctions(model.auctions)
    diagnostics, metrics = evaluate_predictions(model.predict_with_references(test), test)
    assert diagnostics.log10_error.tolist() == [-1, 2]
    assert metrics.iloc[0].mae_log10 == pytest.approx(1.5)
    assert metrics.iloc[0].rmse_log10 == pytest.approx(np.sqrt(2.5))
    assert metrics.iloc[-1].mae_log10 == pytest.approx(1.5)
    assert metrics.iloc[-1].n_valid_predictions == 2
    assert len(metrics) == 5 and np.isnan(metrics.iloc[1].mae_log10)


def test_test_period_by_delivery_or_closure_and_empty_period(auction):
    model = PersistenceBaseline().fit(pd.DataFrame([
        auction("old", "2024-12-29T10:00Z", date="2024-12-31"),
        auction("new_delivery", "2024-12-30T10:00Z", date="2025-01-01"),
        auction("midnight", "2025-01-01T00:00Z", date="2025-01-03"),
    ]))
    assert select_test_auctions(model.auctions).auction_id.tolist() == ["new_delivery", "midnight"]
    assert select_test_auctions(model.auctions, boundary="gate_closure_time_utc").auction_id.tolist() == ["midnight"]
    empty = select_test_auctions(model.auctions, test_start="2030-01-01")
    diagnostics, metrics = evaluate_predictions(model.predict_with_references(empty), empty)
    assert diagnostics.empty and metrics.n_auctions.sum() == 0


def test_zero_negative_missing_prices_and_optional_epsilon(auction):
    model = PersistenceBaseline().fit(pd.DataFrame([
        auction("a", "2025-01-01T10:00Z", 10),
        auction("b", "2025-01-02T10:00Z", 0),
        auction("c", "2025-01-03T10:00Z", -1),
        auction("d", "2025-01-04T10:00Z", 1),
    ]))
    predictions = model.predict_with_references(model.auctions)
    original, metrics = evaluate_predictions(predictions, model.auctions)
    assert metrics.iloc[-1].n_valid_predictions == 3
    assert metrics.iloc[-1].prediction_coverage == .75
    assert metrics.iloc[-1].n_log_evaluated == 0
    assert metrics.iloc[-1].n_actual_zero == 1
    assert metrics.iloc[-1].n_actual_negative == 1
    shifted, metrics = evaluate_predictions(predictions, model.auctions, log_epsilon=.001)
    assert metrics.iloc[-1].n_log_evaluated == 1
    assert shifted.loc[1, "log10_error"] == pytest.approx(np.log10(10.001) - np.log10(.001))
    pd.testing.assert_series_equal(original.marginal_price_pred, shifted.marginal_price_pred)


def test_evaluation_reports_invalid_prices_without_logging_them(auction):
    model = PersistenceBaseline().fit(pd.DataFrame([
        auction("a", "2025-01-01T10:00Z"), auction("b", "2025-01-02T10:00Z"),
    ]))
    forecasts = model.predict_with_references(model.auctions)
    forecasts.loc[1, "marginal_price_pred"] = np.inf
    _, metrics = evaluate_predictions(forecasts, model.auctions)
    assert metrics.iloc[-1].n_prediction_invalid == 1
    assert metrics.iloc[-1].n_prediction_missing == 1
    assert metrics.iloc[-1].n_log_evaluated == 0


@pytest.mark.parametrize("epsilon", [-1, np.nan, np.inf])
def test_bad_epsilon_rejected(epsilon):
    with pytest.raises(ValueError, match="epsilon"):
        evaluate_predictions(pd.DataFrame(), pd.DataFrame(), epsilon)
