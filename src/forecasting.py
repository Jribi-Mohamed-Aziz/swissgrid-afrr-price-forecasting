import argparse
import itertools
import json
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import QuantileRegressor

from .bidding.features import FEATURE_FAMILIES, build_features
from .bidding.market import build_market
from .data_processing import PUBLICATION_DELAY, load_offers

# Harmless joblib/scikit-learn version notice, raised once per tree when the forest is applied.
warnings.filterwarnings("ignore", message=".*sklearn.utils.parallel.delayed.*")

QUANTILES = (0.1, 0.5, 0.9)
BASELINE, EMPIRICAL = "previous_price_baseline", "baseline_empirical_quantiles"
LINEAR, FOREST, GBM = "linear_quantile", "quantile_forest", "gbm_quantile"
MODEL_LABELS = {BASELINE: "Persistence baseline", EMPIRICAL: "Baseline + empirical quantiles",
                LINEAR: "Linear quantile regression", FOREST: "Quantile random forest",
                GBM: "Gradient boosting"}


# --------------------------------------------------------------------------- data

BLOCKS_PER_WEEK = 42


def select_offers(offers, config):
    """Restrict raw offers to the configured delivery window and auction frequencies.

    Anticipated auctions are kept here (data_processing removes them later, after checking
    their metadata). Filtering happens BEFORE features are built, so nothing outside the
    window can leak into a feature.
    """
    date = pd.to_datetime(offers.date)
    keep = pd.Series(True, index=offers.index)
    if config.get("data_start"):
        keep &= date >= pd.Timestamp(config["data_start"])
    if config.get("data_end"):
        keep &= date < pd.Timestamp(config["data_end"])
    if config.get("frequencies"):
        allowed = set(config["frequencies"]) | {"weekly_anticipated"}
        keep &= offers.auction_frequency.isin(allowed)
    return offers.loc[keep].reset_index(drop=True)


def _latest_published(market, source_frequency):
    """For every auction: latest marginal price of `source_frequency`, same direction, any block,
    published (gate closure + 2 h) by the auction's gate closure."""
    left = market[["direction", "gate_closure_time_utc"]].copy()
    left["_pos"] = np.arange(len(left))
    right = market.loc[market.auction_frequency.eq(source_frequency),
                       ["auction_id", "direction", "gate_closure_time_utc", "marginal_price"]].copy()
    right["available_at"] = right.gate_closure_time_utc + PUBLICATION_DELAY
    right = right.sort_values(["available_at", "auction_id"])
    merged = pd.merge_asof(left.sort_values("gate_closure_time_utc"), right[["direction", "available_at", "marginal_price"]],
                           left_on="gate_closure_time_utc", right_on="available_at", by="direction", direction="backward")
    return merged.sort_values("_pos").marginal_price.to_numpy()


def fallback_reference(market):
    """Reference for auctions whose own series has no history yet (2 h rule everywhere):
    1. latest published price of the same frequency and direction, any block;
    2. otherwise (first daily sitting) the latest weekly price of the same direction / 42,
       a week being 42 four-hour blocks (and daily x 42 for a weekly auction)."""
    daily, weekly = _latest_published(market, "daily"), _latest_published(market, "weekly")
    is_daily = market.auction_frequency.eq("daily").to_numpy()
    same = np.where(is_daily, daily, weekly)
    other = np.where(is_daily, weekly / BLOCKS_PER_WEEK, daily * BLOCKS_PER_WEEK)
    return np.where(np.isfinite(same), same, other)


def build_dataset(offers, config):
    """One row per daily/weekly auction: target, reference, features, timing."""
    market = build_market(select_offers(offers, config))
    features = build_features(market, [1.0], config["empirical_window"])
    keep = market.auction_frequency.isin(["daily", "weekly"]).to_numpy()
    market, features = market.loc[keep].reset_index(drop=True), features.loc[keep].reset_index(drop=True)
    columns = [c for family in config["feature_families"] for c in FEATURE_FAMILIES[family]]
    data = market[["auction_id", "date", "direction", "auction_frequency", "time_block",
                   "gate_closure_time_utc", "marginal_price"]].copy()
    data["available_at"] = data.gate_closure_time_utc + PUBLICATION_DELAY
    data["baseline_pred"] = features.ref_price.to_numpy()       # persistence forecast (NaN without history)
    data["reference"] = data.baseline_pred.fillna(pd.Series(fallback_reference(market)))
    data["target"] = np.log10(data.marginal_price) - np.log10(data.reference)
    data["month"] = pd.to_datetime(data.date).dt.to_period("M")
    return data, features[columns].astype(float), columns


def fit_mask(data, month):
    """Training rows for `month`: published before its first gate closure, and with a reference
    from their own series. Fallback-reference rows (series without history, e.g. the launch of
    the daily auctions at 5-20x the weekly price / 42) are predicted but never learned from:
    their ratio is not the quantity the model is meant to learn."""
    first_closure = data.loc[data.month.eq(month), "gate_closure_time_utc"].min()
    return (data.available_at.le(first_closure).to_numpy() & data.target.notna().to_numpy()
            & data.baseline_pred.notna().to_numpy())


# --------------------------------------------------------------------------- models

def gbm_predict(X_train, y_train, X_test, params):
    """Sorted quantile predictions (n_test, 3) of the log10 ratio."""
    out = np.column_stack([
        HistGradientBoostingRegressor(loss="quantile", quantile=q, early_stopping=False, random_state=0,
                                      **params).fit(X_train, y_train).predict(X_test)
        for q in QUANTILES])
    return np.sort(out, axis=1)  # no quantile crossing


def linear_predict(X_train, y_train, X_test, params):
    """L1-penalised linear quantile regression on standardised features (training statistics)."""
    X_train, X_test = np.asarray(X_train, float), np.asarray(X_test, float)
    mean, std = X_train.mean(axis=0), X_train.std(axis=0)
    std[std < 1e-12] = 1.0   # constant columns (e.g. one-hot blocks absent from the window)
    z_train, z_test = (X_train - mean) / std, (X_test - mean) / std
    out = np.column_stack([QuantileRegressor(quantile=q, **{"solver": "highs", **params})
                           .fit(z_train, y_train).predict(z_test) for q in QUANTILES])
    return np.sort(out, axis=1)


class QuantileForest:
    """Quantile regression forest (Meinshausen, 2006) on top of scikit-learn's random forest.

    The forest is grown as usual (mean-squared-error splits). To predict, every training row
    that falls in the same leaf as the new point gets weight 1 / (leaf size), averaged over
    trees; the quantiles are those of the training targets under these weights. One forest
    therefore gives every quantile, and the quantiles can never cross.
    """

    def __init__(self, random_state=0, n_jobs=-1, **params):
        self.forest = RandomForestRegressor(random_state=random_state, n_jobs=n_jobs, **params)

    def fit(self, X, y):
        self.forest.fit(X, y)
        self.y = np.asarray(y, float)
        self.order = np.argsort(self.y, kind="stable")
        self.train_leaves = self.forest.apply(X)                       # (n_train, n_trees)
        self.leaf_sizes = [np.bincount(self.train_leaves[:, t]) for t in range(self.train_leaves.shape[1])]
        return self

    def weights(self, X):
        """(n_new, n_train) neighbourhood weights; each row sums to 1."""
        leaves = self.forest.apply(X)
        w = np.zeros((len(leaves), len(self.y)))
        for t in range(leaves.shape[1]):
            train_leaf = self.train_leaves[:, t]
            w += (leaves[:, t][:, None] == train_leaf[None, :]) / self.leaf_sizes[t][train_leaf][None, :]
        return w / leaves.shape[1]

    def predict_quantiles(self, X, quantiles=QUANTILES, batch=500):
        out = []
        for start in range(0, len(X), batch):   # batches bound the memory of the weight matrix
            cumulative = np.cumsum(self.weights(X[start:start + batch])[:, self.order], axis=1)
            sorted_y = self.y[self.order]
            out.append(np.column_stack([sorted_y[np.argmax(cumulative >= q - 1e-12, axis=1)] for q in quantiles]))
        return np.vstack(out)


def forest_predict(X_train, y_train, X_test, params):
    model = QuantileForest(**params).fit(np.asarray(X_train, float), np.asarray(y_train, float))
    return model.predict_quantiles(np.asarray(X_test, float))


PREDICTORS = {LINEAR: linear_predict, FOREST: forest_predict, GBM: gbm_predict}


def empirical_predict(train, test, window_days):
    """Persistence median; p10/p90 from the past log ratios of the same frequency and direction."""
    out = np.zeros((len(test), 3))
    for (frequency, direction), rows in test.groupby(["auction_frequency", "direction"]):
        past = train[train.auction_frequency.eq(frequency) & train.direction.eq(direction)]
        past = past[past.available_at >= past.available_at.max() - pd.Timedelta(days=window_days)]
        if len(past) >= 10:
            idx = test.index.get_indexer(rows.index)
            out[idx, 0], out[idx, 2] = np.quantile(past.target, [0.1, 0.9])
    return out


def ratio_scores(y, q):
    """Pinball / MAE / coverage of log10-ratio quantiles q (n, 3) against targets y."""
    y = np.asarray(y, float)
    return {"pinball_log10": float(np.mean([pinball(y, q[:, k], tau).mean() for k, tau in enumerate(QUANTILES)])),
            "mae_log10": float(np.mean(np.abs(q[:, 1] - y))),
            "coverage_p10_p90": float(np.mean((y >= q[:, 0]) & (y <= q[:, 2])))}


def walk_forward(data, X, months, models, window_days, empirical=True, train_sample=0, seed=0):
    """Monthly refit of every model in `models` ({name: params}).

    Returns (forecasts, diagnostics): one forecast row per (auction, model) with log10-ratio
    quantiles, and one diagnostics row per (month, model) with the in-sample scores on up to
    `train_sample` training rows next to the out-of-sample scores of the month.
    """
    rows, diagnostics = [], []
    rng = np.random.default_rng(seed)
    for month in months:
        test = data[data.month.eq(month) & data.target.notna()]
        fit = fit_mask(data, month)
        if test.empty or fit.sum() < 50:
            continue
        X_fit, y_fit = X[fit], data.target[fit]
        predictions = {}
        for name, params in models.items():
            if train_sample:
                sample = rng.choice(len(y_fit), size=min(train_sample, len(y_fit)), replace=False)
                X_eval = pd.concat([X.loc[test.index], X_fit.iloc[sample]])
                q = PREDICTORS[name](X_fit, y_fit, X_eval, params)
                predictions[name] = q[:len(test)]
                diagnostics.append({"month": str(month), "model": name, "n_train": int(fit.sum()), "n_test": len(test),
                                    **{f"train_{k}": v for k, v in ratio_scores(y_fit.iloc[sample], q[len(test):]).items()},
                                    **{f"test_{k}": v for k, v in ratio_scores(test.target, q[:len(test)]).items()}})
            else:
                predictions[name] = PREDICTORS[name](X_fit, y_fit, X.loc[test.index], params)
        if empirical:
            predictions[EMPIRICAL] = empirical_predict(data[fit], test, window_days)
        for model, q in predictions.items():
            rows.append(pd.DataFrame({"auction_id": test.auction_id.to_numpy(), "model": model, "fold": str(month),
                                      "n_train": int(fit.sum()), "q10": q[:, 0], "q50": q[:, 1], "q90": q[:, 2]}))
    return pd.concat(rows, ignore_index=True), pd.DataFrame(diagnostics)


def to_prices(forecasts, data):
    """Log10 ratios -> CHF/MW predictions in the PDF format (+ diagnostics)."""
    out = forecasts.merge(data[["auction_id", "reference", "baseline_pred"]], on="auction_id", how="left")
    for q, name in [("q10", "marginal_price_p10"), ("q50", "marginal_price_pred"), ("q90", "marginal_price_p90")]:
        out[name] = out.reference * 10 ** out[q]
    return out


def baseline_rows(data, months):
    test = data[data.month.isin(months)]
    return pd.DataFrame({"auction_id": test.auction_id.to_numpy(), "model": BASELINE, "fold": test.month.astype(str).to_numpy(),
                         "marginal_price_pred": test.baseline_pred.to_numpy(),
                         "marginal_price_p10": np.nan, "marginal_price_p90": np.nan})


# --------------------------------------------------------------------------- metrics

def pinball(actual, predicted, q):
    diff = actual - predicted
    return np.maximum(q * diff, (q - 1) * diff)


def score(frame):
    """Metrics on log10 for one group of predictions joined with actual prices."""
    actual = np.log10(frame.marginal_price.to_numpy())
    p50 = np.log10(frame.marginal_price_pred.to_numpy())
    error = p50 - actual
    row = {"n_auctions": len(frame), "mae_log10": np.mean(np.abs(error)), "rmse_log10": np.sqrt(np.mean(error ** 2)),
           "share_over_forecast": np.mean(error > 0), "median_error_log10": np.median(error)}
    if frame.marginal_price_p10.notna().all():
        p10, p90 = np.log10(frame.marginal_price_p10.to_numpy()), np.log10(frame.marginal_price_p90.to_numpy())
        row["coverage_p10_p90"] = np.mean((actual >= p10) & (actual <= p90))
        row["pinball_log10"] = np.mean([pinball(actual, p, q).mean() for p, q in zip((p10, p50, p90), QUANTILES)])
    else:
        row["coverage_p10_p90"] = np.nan
        row["pinball_log10"] = np.nan
    return row


def metrics(predictions, data, by=("auction_frequency", "direction")):
    """Metrics per model and group, plus an overall row; only auctions every model predicts."""
    joined = predictions.merge(data[["auction_id", "marginal_price", "auction_frequency", "direction", "month"]],
                               on="auction_id", how="left")
    valid = joined.groupby("auction_id").marginal_price_pred.apply(lambda s: s.notna().all())
    joined = joined[joined.auction_id.isin(valid[valid].index)]
    rows = []
    for model, group in joined.groupby("model"):
        for key, part in group.groupby(list(by)):
            rows.append({"model": model, **dict(zip(by, key if isinstance(key, tuple) else (key,))), **score(part)})
        rows.append({"model": model, **{b: "all" for b in by}, **score(group)})
    return pd.DataFrame(rows)


def auction_losses(predictions, data, metric):
    """Per-auction loss on log10: absolute error of p50 ('mae') or mean pinball of p10/p50/p90."""
    joined = predictions.merge(data[["auction_id", "marginal_price", "date"]], on="auction_id")
    actual = np.log10(joined.marginal_price)
    if metric == "mae":
        joined["loss"] = np.abs(np.log10(joined.marginal_price_pred) - actual)
    else:
        columns = ("marginal_price_p10", "marginal_price_pred", "marginal_price_p90")
        joined["loss"] = np.mean([pinball(actual, np.log10(joined[c]), q) for c, q in zip(columns, QUANTILES)], axis=0)
    return joined


def weekly_bootstrap(predictions, data, model_a, model_b, metric="mae", n_resamples=5000, seed=0):
    """Paired block bootstrap over delivery weeks of the loss difference a - b (negative: a is better)."""
    joined = auction_losses(predictions[predictions.model.isin([model_a, model_b])], data, metric)
    wide = joined.pivot(index="auction_id", columns="model", values="loss").dropna()
    weeks = pd.to_datetime(data.set_index("auction_id").loc[wide.index, "date"]).dt.to_period("W-SUN").to_numpy()
    groups = pd.DataFrame({"week": weeks, "diff": (wide[model_a] - wide[model_b]).to_numpy(), "n": 1}).groupby("week").sum()
    rng = np.random.default_rng(seed)
    draws = rng.integers(0, len(groups), size=(n_resamples, len(groups)))
    resampled = groups["diff"].to_numpy()[draws].sum(axis=1) / groups["n"].to_numpy()[draws].sum(axis=1)
    return {"metric": metric, "model_a": model_a, "model_b": model_b, "n_auctions": len(wide), "n_weeks": len(groups),
            "difference_log10": float(groups["diff"].sum() / groups["n"].sum()),
            "ci95_low": float(np.quantile(resampled, 0.025)), "ci95_high": float(np.quantile(resampled, 0.975)),
            "share_resamples_a_better": float(np.mean(resampled < 0))}


def comparison_pairs(models):
    """Every model against the baseline (MAE) and the empirical quantiles (pinball), and
    every other model against the gradient boosting (both metrics)."""
    pairs = [(m, BASELINE, "mae") for m in models] + [(m, EMPIRICAL, "pinball") for m in models]
    if GBM in models:
        pairs += [(m, GBM, metric) for metric in ("mae", "pinball") for m in models if m != GBM]
    return pairs


# --------------------------------------------------------------------------- experiment

def months_between(data, start, end=None):
    months = sorted(data.month.unique())
    lo = pd.Period(start, "M")
    hi = pd.Period(end, "M") if end else months[-1] + 1
    return [m for m in months if lo <= m < hi]


def git_commit():
    from .bidding.experiment import git_commit as commit
    return commit()


def parameter_grid(spec):
    """All parameter dictionaries of one model: fixed parameters + every grid combination."""
    grid = spec.get("grid", {})
    return [{**spec.get("fixed", {}), **dict(zip(grid, values))} for values in itertools.product(*grid.values())]


def simplicity_key(params, prefer):
    """Sort key: smaller = simpler model. `prefer` maps a parameter to "low" or "high"
    (e.g. {"max_depth": "low", "min_samples_leaf": "high"}); None counts as unbounded."""
    key = []
    for name, direction in prefer.items():
        value = params.get(name)
        value = np.inf if value is None else float(value)
        key.append(value if direction == "low" else -value)
    return tuple(key)


def select_parameters(data, X, months, name, spec, window_days, log=print):
    """Monthly walk-forward over the validation months for every grid point of one model.

    Default rule: the parameters with the lowest mean pinball loss. With
    spec["selection"] == "one_standard_error", the SIMPLEST parameters (order given by
    spec["prefer"]) whose mean pinball is within one standard error of the best one are kept
    instead. The standard error is that of the paired per-auction difference to the best
    setting, with delivery weeks as blocks (auctions of one week share market conditions).
    Returns (validation table, chosen parameters)."""
    rows, losses = [], {}
    for params in parameter_grid(spec):
        key = json.dumps(params, sort_keys=True)
        forecasts, _ = walk_forward(data, X, months, {name: params}, window_days, empirical=False)
        priced = to_prices(forecasts, data)
        overall = metrics(priced, data).query("auction_frequency == 'all'").iloc[0]
        losses[key] = auction_losses(priced, data, "pinball").set_index("auction_id")[["date", "loss"]]
        rows.append({"model": name, "params": key, "pinball_log10": overall.pinball_log10,
                     "mae_log10": overall.mae_log10, "coverage_p10_p90": overall.coverage_p10_p90,
                     "n_auctions": overall.n_auctions})
        log(f"validation {name} {params}: pinball {overall.pinball_log10:.4f}, MAE {overall.mae_log10:.4f}, "
            f"coverage {overall.coverage_p10_p90:.2f}")
    table = pd.DataFrame(rows)
    best = table.loc[table.pinball_log10.idxmin(), "params"]
    reference = losses[best]
    table["difference_to_best"], table["difference_se"] = np.nan, np.nan
    for i, key in enumerate(table.params):
        diff = (losses[key].loss - reference.loss).dropna()
        week = pd.to_datetime(reference.loc[diff.index, "date"]).dt.to_period("W-SUN")
        weekly = diff.groupby(week.to_numpy()).agg(["sum", "size"])
        # Ratio-estimator standard error of the mean difference over weekly blocks.
        n, mean = len(weekly), diff.mean()
        se = np.sqrt(((weekly["sum"] - mean * weekly["size"]) ** 2).sum() / (n * (n - 1))) / weekly["size"].mean() if n > 1 else 0.0
        table.loc[i, ["difference_to_best", "difference_se"]] = mean, se
    table["selected"] = False
    if spec.get("selection", "min_pinball") == "one_standard_error":
        eligible = table[table.difference_to_best <= table.difference_se]
        chosen = min(eligible.params, key=lambda p: simplicity_key(json.loads(p), spec["prefer"]))
        log(f"{name}: one-standard-error rule, {len(eligible)} of {len(table)} settings within one SE of the best")
    else:
        chosen = best
    table.loc[table.params.eq(chosen), "selected"] = True
    return table, json.loads(chosen)


def run_forecast_experiment(config, output_dir, offers=None, offers_path=None, verbose=True):
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"{destination} exists; results are never overwritten.")
    log = print if verbose else (lambda *a, **k: None)
    offers = load_offers(offers_path or config["offers_path"]) if offers is None else offers
    data, X, columns = build_dataset(offers, config)
    window = config["empirical_window_days"]
    models = config["models"]

    # 1. Hyper-parameters: monthly walk-forward over the validation period, mean pinball loss.
    validation_months = months_between(data, config["validation_start"], config["test_start"])
    if config.get("require_daily_validation") and not data[data.month.isin(validation_months)].auction_frequency.eq("daily").any():
        raise ValueError("The validation period contains no daily auction: tuning would target another problem.")
    validation, chosen = [], {}
    for name, spec in models.items():
        table, chosen[name] = select_parameters(data, X, validation_months, name, spec, window, log)
        validation.append(table)
        log(f"chosen for {name}: {chosen[name]}")
    validation = pd.concat(validation, ignore_index=True)

    # 2. Test: monthly walk-forward with frozen hyper-parameters (+ train-set diagnostics).
    test_months = months_between(data, config["test_start"], config.get("test_end"))
    forecasts, fold_diagnostics = walk_forward(data, X, test_months, chosen, window,
                                               train_sample=config.get("train_diagnostic_sample", 1000))
    forecasts = to_prices(forecasts, data)
    predictions = pd.concat([forecasts[["auction_id", "model", "fold", "marginal_price_pred",
                                        "marginal_price_p10", "marginal_price_p90"]],
                             baseline_rows(data, test_months)], ignore_index=True)
    table = metrics(predictions, data)
    by_month = metrics(predictions, data, by=("month",))
    comparisons = pd.DataFrame([weekly_bootstrap(predictions, data, a, b, metric)
                                for a, b, metric in comparison_pairs(list(models))])
    n_missing = int(predictions[predictions.model.eq(BASELINE)].marginal_price_pred.isna().sum())
    best_validation = validation.loc[validation.groupby("model").pinball_log10.idxmin()]
    submission_model = config.get("submission_model") or best_validation.loc[best_validation.pinball_log10.idxmin(), "model"]

    # 3. Save: the prediction file (one row per test auction) and the evaluation tables.
    destination.mkdir(parents=True)
    pdf_columns = ["auction_id", "marginal_price_pred", "marginal_price_p10", "marginal_price_p90", "model"]
    predictions[predictions.model.eq(submission_model)][pdf_columns].to_csv(destination / "predictions.csv", index=False)
    predictions.to_parquet(destination / "predictions_all_models.parquet", index=False)
    table.to_csv(destination / "test_metrics.csv", index=False)
    by_month.to_csv(destination / "test_metrics_by_month.csv", index=False)
    comparisons.to_csv(destination / "test_comparisons.csv", index=False)
    validation.to_csv(destination / "validation.csv", index=False)
    fold_diagnostics.to_csv(destination / "fold_diagnostics.csv", index=False)
    periods = {name: {"n_auctions": int(data.month.isin(months).sum()),
                      "first_month": str(months[0]) if months else None, "last_month": str(months[-1]) if months else None}
               for name, months in [("validation", validation_months), ("test", test_months)]}
    report = {"config": config, "git_commit": git_commit(), "features": columns, "chosen_params": chosen,
              "submission_model": submission_model, "periods": periods,
              "data_window": {"first_delivery": str(pd.to_datetime(data.date).min().date()),
                              "last_delivery": str(pd.to_datetime(data.date).max().date()),
                              "n_auctions": int(len(data)),
                              "frequencies": sorted(data.auction_frequency.unique())},
              "validation_months": [str(m) for m in validation_months], "test_months": [str(m) for m in test_months],
              "n_test_auctions": int(predictions[predictions.model.eq(submission_model)].shape[0]),
              "n_test_auctions_without_baseline": n_missing,
              "note": "Metrics compare models on the auctions every model predicts (the baseline has no "
                      "prediction for the first auction of each series). Errors are log10(pred) - log10(actual)."}
    # 4. Optional overfitting study: the model of `study["model"]` with reference settings
    #    ("chosen" = the parameters selected above) under the same walk-forward.
    study = config.get("overfitting_study")
    if study:
        settings = {label: chosen[study["model"]] if params == "chosen" else params
                    for label, params in study["settings"].items()}
        report["overfitting_study_settings"] = settings
        overfitting_study(config, settings, offers=offers, model=study["model"],
                          train_sample=config.get("train_diagnostic_sample", 1000), log=log
                          ).to_csv(destination / "overfitting_study.csv", index=False)
    (destination / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log(table.round(4).to_string())
    log(comparisons.round(4).to_string())
    return table, comparisons


# --------------------------------------------------------------------------- analysis helpers

def overfitting_study(config, param_sets, offers=None, model=FOREST, train_sample=1000, log=print):
    """Train-versus-held-out scores of one model under several parameter sets.

    Every parameter set goes through the same monthly walk-forward on the validation and on
    the test months of `config`, with the in-sample scores of each refit. Returns one row per
    (parameter set, period, month)."""
    offers = load_offers(config["offers_path"]) if offers is None else offers
    data, X, _ = build_dataset(offers, config)
    periods = {"validation": months_between(data, config["validation_start"], config["test_start"]),
               "test": months_between(data, config["test_start"], config.get("test_end"))}
    rows = []
    for label, params in param_sets.items():
        for period, months in periods.items():
            _, diagnostics = walk_forward(data, X, months, {model: params}, config["empirical_window_days"],
                                          empirical=False, train_sample=train_sample)
            rows.append(diagnostics.assign(setting=label, period=period, params=json.dumps(params, sort_keys=True)))
            log(f"overfitting study, {label} / {period}: "
                f"train pinball {diagnostics.train_pinball_log10.mean():.4f}, "
                f"held-out pinball {diagnostics.test_pinball_log10.mean():.4f}")
    return pd.concat(rows, ignore_index=True)


def family_importance(data, X, model, params, fit_month, eval_months, families, n_repeats=5, seed=0):
    """Permutation importance by feature family: increase of the p50 MAE (log10) on
    `eval_months` when all columns of one family are shuffled together (rows permuted jointly).
    The model is fitted once, on the rows available before `fit_month`."""
    fit = fit_mask(data, fit_month)
    evaluation = data[data.month.isin(eval_months) & data.target.notna()]
    X_eval = X.loc[evaluation.index]
    if model == FOREST:   # fit the forest once and reuse it for every shuffled copy
        forest = QuantileForest(**params).fit(X[fit].to_numpy(float), data.target[fit].to_numpy(float))
        predict = lambda frame: forest.predict_quantiles(frame.to_numpy(float))
    else:
        predict = lambda frame: PREDICTORS[model](X[fit], data.target[fit], frame, params)
    base = np.mean(np.abs(predict(X_eval)[:, 1] - evaluation.target))
    rng = np.random.default_rng(seed)
    rows = []
    for family, columns in families.items():
        columns = [c for c in columns if c in X.columns]
        increases = []
        for _ in range(n_repeats):
            shuffled = X_eval.copy()
            shuffled[columns] = X_eval[columns].to_numpy()[rng.permutation(len(X_eval))]
            increases.append(np.mean(np.abs(predict(shuffled)[:, 1] - evaluation.target)) - base)
        rows.append({"model": model, "family": family, "mae_increase": float(np.mean(increases)),
                     "mae_increase_std": float(np.std(increases))})
    return pd.DataFrame(rows)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offers", type=Path)
    args = parser.parse_args()
    config = json.loads(args.config.read_text(encoding="utf-8"))
    run_forecast_experiment(config, args.output_dir, offers_path=args.offers)


if __name__ == "__main__":
    main()
