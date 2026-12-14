import json

import numpy as np
import pandas as pd
import pytest

from src.baseline import PersistenceBaseline
from src.data_processing import build_targets
from src.forecasting import (BASELINE, EMPIRICAL, FOREST, GBM, LINEAR, QUANTILES, QuantileForest, build_dataset,
                             fit_mask, linear_predict, metrics, pinball, run_forecast_experiment, score,
                             select_offers, select_parameters, simplicity_key, walk_forward)
from test_bidding import synthetic_daily_and_weekly_offers

GBM_PARAMS = {"max_iter": 20, "learning_rate": 0.1, "max_leaf_nodes": 7, "min_samples_leaf": 5}


def config():
    return {"empirical_window": 10, "feature_families": ["price", "book", "calendar", "cross", "weekly"],
            "validation_start": "2026-02-01", "test_start": "2026-03-01", "empirical_window_days": 60,
            "train_diagnostic_sample": 50,
            "models": {
                LINEAR: {"fixed": {"solver": "highs"}, "grid": {"alpha": [0.01]}},
                FOREST: {"fixed": {"n_estimators": 20, "max_features": 0.5},
                         "grid": {"max_depth": [3, None], "min_samples_leaf": [5]},
                         "selection": "one_standard_error", "prefer": {"min_samples_leaf": "high", "max_depth": "low"}},
                GBM: {"fixed": {"max_iter": 20, "l2_regularization": 1.0},
                      "grid": {"learning_rate": [0.1], "max_leaf_nodes": [7], "min_samples_leaf": [5, 10]}}},
            "overfitting_study": {"model": FOREST, "settings": {"original": {"n_estimators": 20, "min_samples_leaf": 5},
                                                                 "regularised": "chosen"}}}


@pytest.fixture(scope="module")
def offers():
    return synthetic_daily_and_weekly_offers(weeks=14)


@pytest.fixture(scope="module")
def dataset(offers):
    return build_dataset(offers, config())


def test_reference_is_the_team_persistence_baseline(offers, dataset):
    data, _, _ = dataset
    targets = build_targets(offers)
    baseline = PersistenceBaseline().fit(targets).predict_with_references(targets)
    joined = data.merge(baseline[["auction_id", "marginal_price_pred"]], on="auction_id")
    assert len(joined) == len(data)
    np.testing.assert_allclose(joined.baseline_pred, joined.marginal_price_pred, rtol=1e-6)


def test_training_rows_are_published_before_the_month(dataset):
    data, _, _ = dataset
    month = pd.Period("2026-03", "M")
    fit = fit_mask(data, month)
    first_closure = data.loc[data.month.eq(month), "gate_closure_time_utc"].min()
    assert fit.any() and data.available_at[fit].max() <= first_closure
    assert not (fit & data.month.eq(month).to_numpy()).any()
    assert data.baseline_pred[fit].notna().all()  # fallback-reference rows are never learned from


@pytest.mark.parametrize("model,params", [(GBM, GBM_PARAMS), (LINEAR, {"alpha": 0.01}),
                                          (FOREST, {"n_estimators": 20, "min_samples_leaf": 5})])
def test_month_forecast_ignores_data_after_the_month(offers, model, params):
    """March forecasts must not change when every auction after March is removed."""
    full_data, full_X, _ = build_dataset(offers, config())
    cut = offers[pd.to_datetime(offers.date) < "2026-04-01"]
    cut_data, cut_X, _ = build_dataset(cut, config())
    month = [pd.Period("2026-03", "M")]
    a, _ = walk_forward(full_data, full_X, month, {model: params}, 60)
    b, _ = walk_forward(cut_data, cut_X, month, {model: params}, 60)
    pd.testing.assert_frame_equal(a.sort_values(["model", "auction_id"]).reset_index(drop=True),
                                  b.sort_values(["model", "auction_id"]).reset_index(drop=True))


def test_select_offers_restricts_dates_and_frequencies(offers):
    selected = select_offers(offers, {"data_start": "2026-02-01", "data_end": "2026-03-01", "frequencies": ["weekly"]})
    dates = pd.to_datetime(selected.date)
    assert dates.min() >= pd.Timestamp("2026-02-01") and dates.max() < pd.Timestamp("2026-03-01")
    assert set(selected.auction_frequency) <= {"weekly", "weekly_anticipated"}
    assert len(select_offers(offers, {})) == len(offers)


def test_weekly_only_dataset_never_sees_daily_auctions(offers):
    data, X, _ = build_dataset(offers, {**config(), "frequencies": ["weekly"], "feature_families": ["price", "cross"]})
    assert data.auction_frequency.eq("weekly").all()
    assert X.loc[data.baseline_pred.notna(), "weekly_per_block_vs_ref"].eq(0).all()


def test_quantile_forest_weights_and_quantiles():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(300, 3))
    y = X[:, 0] + rng.normal(scale=0.5, size=300)
    forest = QuantileForest(n_estimators=30, min_samples_leaf=10).fit(X, y)
    w = forest.weights(X[:20])
    np.testing.assert_allclose(w.sum(axis=1), 1.0)
    q = forest.predict_quantiles(X[:20])
    assert (np.diff(q, axis=1) >= 0).all()        # never crossing
    assert np.isin(q, y).all()                    # quantiles are observed training targets
    # A single leaf (stump-like forest) gives the plain empirical quantiles of y.
    stump = QuantileForest(n_estimators=5, max_depth=0 + 1, min_samples_leaf=300).fit(X, y)
    expected = [np.sort(y)[int(np.ceil(t * len(y))) - 1] for t in QUANTILES]
    np.testing.assert_allclose(stump.predict_quantiles(X[:1])[0], expected)


def test_linear_model_ignores_constant_columns():
    rng = np.random.default_rng(0)
    X = np.column_stack([rng.normal(size=200), np.zeros(200)])
    y = 0.5 * X[:, 0] + rng.normal(scale=0.1, size=200)
    q = linear_predict(X, y, X[:10], {"alpha": 0.0})
    assert np.isfinite(q).all() and (np.diff(q, axis=1) >= 0).all()


def test_one_standard_error_rule_prefers_the_simpler_forest(dataset):
    data, X, _ = dataset
    spec = config()["models"][FOREST]
    table, chosen = select_parameters(data, X, [pd.Period("2026-02", "M")], FOREST, spec, 60, log=lambda *a: None)
    eligible = table[table.difference_to_best <= table.difference_se]
    assert table.selected.sum() == 1 and table.loc[table.pinball_log10.idxmin(), "difference_to_best"] == 0
    simplest = min(eligible.params, key=lambda p: simplicity_key(json.loads(p), spec["prefer"]))
    assert json.loads(simplest) == chosen
    assert simplicity_key({"max_depth": 3}, {"max_depth": "low"}) < simplicity_key({"max_depth": None}, {"max_depth": "low"})


def test_pinball_and_score_known_answers():
    assert pinball(np.array([1.0]), np.array([0.0]), 0.9)[0] == pytest.approx(0.9)
    assert pinball(np.array([0.0]), np.array([1.0]), 0.9)[0] == pytest.approx(0.1)
    frame = pd.DataFrame({"marginal_price": [10.0, 100.0], "marginal_price_pred": [100.0, 100.0],
                          "marginal_price_p10": [1.0, 1.0], "marginal_price_p90": [1000.0, 50.0]})
    s = score(frame)
    assert s["mae_log10"] == pytest.approx(0.5) and s["rmse_log10"] == pytest.approx(np.sqrt(0.5))
    assert s["coverage_p10_p90"] == 0.5 and s["share_over_forecast"] == 0.5


def test_experiment_outputs(offers, tmp_path):
    run_forecast_experiment(config(), tmp_path / "run", offers=offers, verbose=False)
    run = tmp_path / "run"
    pred = pd.read_csv(run / "predictions.csv")
    report = json.loads((run / "report.json").read_text(encoding="utf-8"))
    assert list(pred.columns) == ["auction_id", "marginal_price_pred", "marginal_price_p10", "marginal_price_p90", "model"]
    assert pred.auction_id.is_unique and pred.model.eq(report["submission_model"]).all()
    assert (pred.marginal_price_p10 <= pred.marginal_price_pred).all()
    assert (pred.marginal_price_pred <= pred.marginal_price_p90).all()
    data, _, _ = build_dataset(offers, config())
    expected = set(data.loc[pd.to_datetime(data.date) >= "2026-03-01", "auction_id"])
    assert set(pred.auction_id) == expected
    table = pd.read_csv(run / "test_metrics.csv")
    assert set(table.model) == {LINEAR, FOREST, GBM, EMPIRICAL, BASELINE}
    validation = pd.read_csv(run / "validation.csv")
    assert validation.groupby("model").selected.sum().eq(1).all()
    folds = pd.read_csv(run / "fold_diagnostics.csv")
    assert {"train_pinball_log10", "test_pinball_log10"} <= set(folds.columns)
    study = pd.read_csv(run / "overfitting_study.csv")
    assert set(study.setting) == {"original", "regularised"} and set(study.period) == {"validation", "test"}
    assert QUANTILES == (0.1, 0.5, 0.9)


def test_every_auction_has_a_reference_published_before_closure(dataset):
    """Including the very first daily sitting (fallback: weekly price / 42)."""
    data, _, _ = dataset
    first_daily = data[data.auction_frequency.eq("daily")].gate_closure_time_utc.min()
    assert data.loc[data.gate_closure_time_utc.gt(data.gate_closure_time_utc.min() + pd.Timedelta(days=14)),
                    "reference"].notna().all()
    first = data[data.gate_closure_time_utc.eq(first_daily) & data.auction_frequency.eq("daily")]
    assert first.baseline_pred.isna().all() and first.reference.notna().all()


def test_metrics_only_use_auctions_every_model_predicts(dataset):
    data, _, _ = dataset
    ids = data.auction_id.iloc[-4:].tolist()
    predictions = pd.DataFrame({"auction_id": ids * 2, "model": [GBM] * 4 + [BASELINE] * 4,
                                "marginal_price_pred": [10.0, 10.0, 10.0, 10.0, np.nan, 10.0, 10.0, 10.0],
                                "marginal_price_p10": [5.0] * 4 + [np.nan] * 4,
                                "marginal_price_p90": [20.0] * 4 + [np.nan] * 4})
    table = metrics(predictions, data)
    assert table.query("auction_frequency == 'all'").n_auctions.eq(3).all()
