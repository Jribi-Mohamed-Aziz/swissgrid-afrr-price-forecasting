"""Select test auctions, audit references, and calculate log-price errors."""

import numpy as np
import pandas as pd

from .baseline import REFERENCE_COLUMNS
from .data_processing import METADATA_COLUMNS, PUBLICATION_DELAY, SERIES_COLUMNS, require_columns


def select_test_auctions(targets, test_start="2025-01-01", boundary="date"):
    """Return test rows only; the full target table must still be kept as history."""
    if boundary not in ["date", "gate_closure_time_utc"]:
        raise ValueError("boundary must be date or gate_closure_time_utc.")
    start = pd.Timestamp(test_start)
    if pd.isna(start) or start.tzinfo is not None or start != start.normalize():
        raise ValueError("test_start must be a timezone-free calendar date.")
    if boundary == "gate_closure_time_utc":
        start = start.tz_localize("UTC")
    return targets.loc[targets[boundary] >= start].copy()


def check_references(predictions, targets):
    """Check IDs, metadata, series, availability, and the copied historical price."""
    require_columns(predictions, [*METADATA_COLUMNS, *REFERENCE_COLUMNS, "marginal_price_pred", "missing_reference"])
    if predictions.auction_id.duplicated().any():
        raise ValueError("Duplicate prediction auction_id.")
    lookup = targets.set_index("auction_id")
    if not predictions.auction_id.isin(lookup.index).all():
        raise ValueError("Unknown target auction ID in predictions.")
    missing = predictions.reference_auction_id.isna()
    if not missing.eq(predictions.missing_reference).all():
        raise ValueError("Inconsistent missing_reference flag.")
    if predictions.loc[missing, "marginal_price_pred"].notna().any():
        raise ValueError("Prediction without a historical reference.")
    if predictions.loc[missing, REFERENCE_COLUMNS[1:]].notna().any().any():
        raise ValueError("Reference timestamps without a reference ID.")

    used = predictions.loc[~missing].reset_index(drop=True)
    if used.empty:
        return
    if not used.reference_auction_id.isin(lookup.index).all():
        raise ValueError("Unknown historical reference ID.")
    source = lookup.loc[used.reference_auction_id].reset_index(drop=True)
    actual_target = lookup.loc[used.auction_id].reset_index(drop=True)
    for column in METADATA_COLUMNS[1:]:
        if not used[column].eq(actual_target[column]).all():
            raise ValueError(f"Prediction metadata disagree with targets: {column}")
    for column in SERIES_COLUMNS:
        if not source[column].eq(used[column]).all():
            raise ValueError(f"Reference from a different series: {column}")
    available = source.gate_closure_time_utc + PUBLICATION_DELAY
    if not available.le(used.gate_closure_time_utc).all():
        raise ValueError("Leakage: reference results were not available by target closure.")
    if used.auction_id.eq(used.reference_auction_id).any():
        raise ValueError("Leakage: an auction references itself.")
    if not source.gate_closure_time_utc.eq(used.reference_gate_closure_time_utc).all():
        raise ValueError("Reference closure disagrees with source.")
    if not available.eq(used.reference_available_at).all():
        raise ValueError("Reference availability disagrees with source.")
    if not np.array_equal(source.marginal_price.to_numpy(), used.marginal_price_pred.to_numpy()):
        raise ValueError("Prediction does not equal the original reference price.")


def evaluate_predictions(predictions, test_targets, log_epsilon=0.0):
    """Return diagnostics and metrics for four groups plus a pooled overall row.

    Default: log10(prediction) - log10(actual), only for finite positive pairs.
    Optional epsilon: log10(p + epsilon) on BOTH sides for nonnegative prices.
    Negatives are always excluded from logs. Original CHF/MW prices never change.
    """
    if not np.isfinite(log_epsilon) or log_epsilon < 0:
        raise ValueError("log_epsilon must be finite and nonnegative.")
    if predictions.auction_id.duplicated().any() or test_targets.auction_id.duplicated().any():
        raise ValueError("Duplicate auction IDs in evaluation inputs.")
    if set(predictions.auction_id) != set(test_targets.auction_id):
        raise ValueError("Predictions must contain exactly one row for every test auction.")
    if "marginal_price" in predictions:
        raise ValueError("Pass forecasts without actual prices; evaluation joins actuals separately.")
    diagnostics = predictions.merge(
        test_targets[["auction_id", "marginal_price"]],
        on="auction_id", how="left", validate="one_to_one",
    )
    actual = pd.to_numeric(diagnostics.marginal_price, errors="coerce").astype(float)
    predicted = pd.to_numeric(diagnostics.marginal_price_pred, errors="coerce").astype(float)
    finite_prediction = np.isfinite(predicted)
    finite_pair = finite_prediction & np.isfinite(actual)
    if log_epsilon == 0:
        valid_log = finite_pair & actual.gt(0) & predicted.gt(0)
    else:
        valid_log = finite_pair & actual.ge(0) & predicted.ge(0)
    diagnostics["valid_prediction"] = finite_prediction
    diagnostics["valid_log_pair"] = valid_log
    diagnostics["prediction_error_chf_per_mw"] = predicted - actual
    diagnostics["log10_error"] = np.nan
    diagnostics.loc[valid_log, "log10_error"] = (
        np.log10(predicted[valid_log] + log_epsilon) - np.log10(actual[valid_log] + log_epsilon)
    )

    rows = []
    groups = [(frequency, direction) for frequency in ["daily", "weekly"]
              for direction in ["upwards", "downwards"]]
    for frequency, direction in [*groups, ("overall", "all")]:
        if frequency == "overall":
            group = diagnostics
        else:
            group = diagnostics.loc[diagnostics.auction_frequency.eq(frequency) & diagnostics.direction.eq(direction)]
        errors = group.loc[group.valid_log_pair, "log10_error"]
        n_auctions = len(group)
        row = {
            "auction_frequency": frequency, "direction": direction,
            "n_auctions": n_auctions,
            "n_valid_predictions": int(group.valid_prediction.sum()),
            "prediction_coverage": float(group.valid_prediction.mean()) if n_auctions else np.nan,
            "n_missing_reference": int(group.missing_reference.sum()),
            "n_log_evaluated": len(errors),
            "log_evaluation_coverage": len(errors) / n_auctions if n_auctions else np.nan,
            "mae_log10": float(errors.abs().mean()) if len(errors) else np.nan,
            "rmse_log10": float(np.sqrt((errors ** 2).mean())) if len(errors) else np.nan,
            "log_epsilon": log_epsilon,
        }
        for label, column in [("actual", "marginal_price"), ("prediction", "marginal_price_pred")]:
            raw = group[column]
            price = pd.to_numeric(raw, errors="coerce").astype(float)
            row[f"n_{label}_missing"] = int(raw.isna().sum())
            row[f"n_{label}_invalid"] = int((raw.notna() & ~np.isfinite(price)).sum())
            row[f"n_{label}_zero"] = int(price.eq(0).sum())
            row[f"n_{label}_negative"] = int((np.isfinite(price) & price.lt(0)).sum())
        rows.append(row)
    return diagnostics, pd.DataFrame(rows)
