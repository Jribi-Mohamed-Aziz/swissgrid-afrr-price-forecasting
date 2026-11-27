from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.dataset as ds


SERIES_COLUMNS = ["direction", "auction_frequency", "time_block"]
METADATA_COLUMNS = ["auction_id", "date", "gate_closure_time_utc", *SERIES_COLUMNS]
DAILY_BLOCKS = {"00_04", "04_08", "08_12", "12_16", "16_20", "20_24"}
PUBLICATION_DELAY = pd.Timedelta(hours=2)


def require_columns(frame, columns):
    """Fail clearly if a DataFrame does not have the agreed input columns."""
    missing = sorted(set(columns) - set(frame.columns))
    if missing:
        raise ValueError(f"Missing required columns: {missing}")


def require_booleans(values, name):
    """Reject missing values and strings such as 'False' instead of guessing."""
    valid = values.map(lambda value: isinstance(value, (bool, np.bool_)))
    if not valid.all():
        raise ValueError(f"{name} must contain nonmissing True/False booleans.")


def check_metadata_consistency(offers, columns):
    """Require one distinct metadata value per auction, including missing values."""
    counts = offers.groupby("auction_id", observed=True)[columns].nunique(dropna=False)
    conflicts = counts.gt(1)
    if conflicts.any().any():
        fields = conflicts.columns[conflicts.any()].tolist()
        count = int(conflicts.any(axis=1).sum())
        raise ValueError(f"Inconsistent metadata in {count} auctions; fields: {fields}")


def load_offers(data_path):
    """Read the offers/ root with PyArrow and return only aFRR bid rows."""
    path = Path(data_path)
    if not path.exists():
        raise FileNotFoundError(f"Offers path does not exist: {path}")
    schema = ds.dataset(str(path), format="parquet", partitioning="hive").schema
    if "auction_type" not in schema.names:
        raise ValueError("Pass the offers/ root, including its auction_type Hive partitions.")
    return pd.read_parquet(path, engine="pyarrow", filters=[("auction_type", "==", "aFRR")])


def inspect_data(frame, price_column):
    """Return a small JSON-compatible quality summary; no individual bid records."""
    summary = {
        "rows": len(frame),
        "dtypes": {column: str(dtype) for column, dtype in frame.dtypes.items()},
        "missing_values": {column: int(n) for column, n in frame.isna().sum().items()},
        "exact_duplicate_rows": int(frame.duplicated().sum()),
    }
    if "auction_id" in frame:
        summary["unique_auctions"] = int(frame.auction_id.nunique())
        summary["repeated_auction_id_rows"] = int(frame.auction_id.duplicated().sum())
    for column in ["auction_type", *SERIES_COLUMNS, "accepted", "is_anticipated", "power_price_unit"]:
        if column in frame:
            summary[column + "_counts"] = {
                str(value): int(n) for value, n in frame[column].value_counts(dropna=False).items()
            }
    if price_column in frame:
        original = frame[price_column]
        price = pd.to_numeric(original, errors="coerce").astype(float)
        finite = np.isfinite(price)
        summary["price_quality"] = {
            "missing": int(original.isna().sum()),
            "invalid_or_infinite": int((~finite & original.notna()).sum()),
            "zero": int((finite & price.eq(0)).sum()),
            "negative": int((finite & price.lt(0)).sum()),
        }
        summary["price_quantiles"] = {
            str(q): None if pd.isna(value) else float(value)
            for q, value in price[finite].quantile([0, 0.1, 0.5, 0.9, 1]).items()
        }
    return summary


def filter_offers(offers):
    """Keep regular aFRR daily/weekly bids after checking filter metadata."""
    require_columns(offers, [*METADATA_COLUMNS, "auction_type", "is_anticipated", "accepted", "power_price"])
    if offers.auction_type.isna().any():
        raise ValueError("Missing auction_type; product scope cannot be verified.")
    result = offers.loc[offers.auction_type.eq("aFRR")].copy()
    if result.auction_id.isna().any() or result.auction_id.astype(str).str.strip().eq("").any():
        raise ValueError("Missing auction_id.")
    require_booleans(result.is_anticipated, "is_anticipated")
    check_metadata_consistency(result, ["auction_frequency", "is_anticipated"])
    anticipated = result.is_anticipated | result.auction_frequency.eq("weekly_anticipated")
    result = result.loc[~anticipated].copy()
    if not result.auction_frequency.isin(["daily", "weekly"]).all():
        raise ValueError("Unknown or missing auction_frequency.")
    if result.empty:
        raise ValueError("No regular aFRR auctions remain after filtering.")
    require_booleans(result.accepted, "accepted")
    if "power_price_unit" in result and not result.power_price_unit.eq("CHF/MW").fillna(False).all():
        raise ValueError("Expected nonmissing power_price_unit = CHF/MW.")
    return result.reset_index(drop=True)


def normalize_metadata(frame):
    """Validate dates/series and return a copy with UTC closures and weekly block ''.

    Naive closure timestamps are rejected; their intended timezone must be resolved
    upstream. Delivery date is a calendar label, not an instant to shift into UTC.
    """
    require_columns(frame, METADATA_COLUMNS)
    result = frame.copy()
    if result.auction_id.isna().any() or result.auction_id.astype(str).str.strip().eq("").any():
        raise ValueError("Missing auction_id.")
    result["auction_id"] = result.auction_id.astype(str)
    aliases = {"up": "upwards", "upward": "upwards", "upwards": "upwards",
               "down": "downwards", "downward": "downwards", "downwards": "downwards"}
    result["direction"] = result.direction.map(aliases)
    if result.direction.isna().any():
        raise ValueError("Unknown or missing direction.")
    if not result.auction_frequency.isin(["daily", "weekly"]).all():
        raise ValueError("Expected daily or weekly auction_frequency.")
    daily = result.auction_frequency.eq("daily")
    blocks = result.time_block.astype("string").fillna("").str.strip()
    if not blocks[daily].isin(DAILY_BLOCKS).all():
        raise ValueError("Daily time_block must be one of the six HH_HH blocks.")
    if not blocks[~daily].isin(["", "week"]).all():
        raise ValueError("Weekly time_block must be empty or 'week'.")
    result["time_block"] = blocks.where(daily, "")

    dates, closures = [], []
    for date_value, closure_value in zip(result.date, result.gate_closure_time_utc):
        try:
            if isinstance(date_value, (int, float, np.number)) or isinstance(closure_value, (int, float, np.number)):
                raise ValueError("Numeric timestamps are ambiguous.")
            date = pd.Timestamp(date_value)
            closure = pd.Timestamp(closure_value)
            if pd.isna(date) or pd.isna(closure):
                raise ValueError("Missing date or gate closure.")
            if date != date.normalize():
                raise ValueError("Delivery date must be a calendar date at midnight.")
            if closure.tzinfo is None:
                raise ValueError("Gate closure must include its timezone; naive timestamps are not assumed UTC.")
            dates.append(pd.Timestamp(date.date()))
            closures.append(closure.tz_convert("UTC"))
        except (ValueError, TypeError, OverflowError) as error:
            raise ValueError(f"Invalid date/closure: {error}") from error
    result["date"] = pd.Series(dates, index=result.index, dtype="datetime64[ns]")
    result["gate_closure_time_utc"] = pd.Series(closures, index=result.index, dtype="datetime64[ns, UTC]")
    return result


def validate_targets(targets):
    """Validate an existing aFRR target table and compute availability from closures.

    Optional product/anticipated columns are checked when present. Without them,
    the caller must supply a prefiltered Track A target table; the runner records
    this provenance limitation in its report.
    """
    require_columns(targets, [*METADATA_COLUMNS, "marginal_price"])
    result = targets.copy()
    if "auction_type" in result:
        if not result.auction_type.eq("aFRR").fillna(False).all():
            raise ValueError("Targets must contain only aFRR auctions.")
    if "is_anticipated" in result:
        require_booleans(result.is_anticipated, "is_anticipated")
        if result.is_anticipated.any():
            raise ValueError("Targets contain anticipated auctions; filter them upstream.")
    result = normalize_metadata(result)
    if result.empty:
        raise ValueError("Targets are empty.")
    if result.auction_id.duplicated().any():
        raise ValueError("Duplicate auction_id in auction-level targets.")
    prices = pd.to_numeric(result.marginal_price, errors="coerce").astype(float)
    boolean_price = result.marginal_price.map(lambda value: isinstance(value, (bool, np.bool_)))
    if not np.isfinite(prices).all() or boolean_price.any():
        raise ValueError("Target prices must be numeric and finite; resolve missing/invalid prices upstream.")
    result["marginal_price"] = prices
    result["auction_type"] = "aFRR"
    result["is_anticipated"] = False
    result["available_at"] = result.gate_closure_time_utc + PUBLICATION_DELAY
    columns = [*METADATA_COLUMNS, "auction_type", "is_anticipated", "marginal_price", "available_at"]
    return result[columns].sort_values(["gate_closure_time_utc", "auction_id"]).reset_index(drop=True)


def build_targets(offers):
    """Convert raw bids to one maximum accepted price per auction, with no guessing."""
    clean = normalize_metadata(filter_offers(offers))
    check_metadata_consistency(clean, METADATA_COLUMNS[1:])
    accepted = clean.loc[clean.accepted].copy()
    missing_targets = ~clean.auction_id.isin(accepted.auction_id)
    if missing_targets.any():
        raise ValueError("An aFRR auction has no accepted bids; investigate instead of silently dropping it.")
    prices = pd.to_numeric(accepted.power_price, errors="coerce").astype(float)
    boolean_price = accepted.power_price.map(lambda value: isinstance(value, (bool, np.bool_)))
    if not np.isfinite(prices).all() or boolean_price.any():
        raise ValueError("Missing/invalid accepted power_price: the true maximum is unknown.")
    accepted["power_price"] = prices
    maximum = accepted.groupby("auction_id", observed=True).power_price.max()

    # Taking one metadata row is safe only AFTER the consistency check above.
    targets = clean[METADATA_COLUMNS].drop_duplicates("auction_id").copy()
    targets["marginal_price"] = targets.auction_id.map(maximum)
    return validate_targets(targets)


def compare_targets(existing, rebuilt):
    """Require reused targets to match the bids exactly when both inputs are supplied."""
    columns = [*METADATA_COLUMNS, "marginal_price"]
    left = existing[columns].sort_values("auction_id").reset_index(drop=True)
    right = rebuilt[columns].sort_values("auction_id").reset_index(drop=True)
    try:
        pd.testing.assert_frame_equal(left, right, check_dtype=False, check_exact=True)
    except AssertionError as error:
        raise ValueError("Existing targets disagree with the supplied bids; resolve before reuse.") from error
