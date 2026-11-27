"""Run Baseline A from raw offers or existing auction targets.

Example: python -m src.pipeline --offers data/offers --output-dir results/run_01
"""

import argparse
import json
from pathlib import Path

import pandas as pd

from .baseline import MODEL_NAME, PersistenceBaseline
from .data_processing import build_targets, compare_targets, inspect_data, load_offers, validate_targets
from .evaluation import check_references, evaluate_predictions, select_test_auctions


def run_pipeline(offers_path=None, targets_path=None, output_dir="results/run_01",
                 test_start="2025-01-01", boundary="date", log_epsilon=0.0,
                 synthetic=False):
    """Load, validate, forecast, evaluate, and save a fresh local result directory.

    Both input paths can be supplied: existing targets are then verified against
    the bids and reused. No input file or existing result directory is overwritten.
    Returns the metrics table; all detailed outputs stay in output_dir.
    """
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError("Choose a new output directory; existing runs are never overwritten.")
    if offers_path is None and targets_path is None:
        raise ValueError("Supply an offers/ path or targets.parquet path.")
    report = {
        "data_kind": "SYNTHETIC" if synthetic else "user_supplied",
        "model": MODEL_NAME, "test_start": test_start, "test_boundary": boundary,
        "publication_delay_hours": 2, "log_epsilon": log_epsilon,
        "offers_path": str(Path(offers_path).resolve()) if offers_path else None,
        "targets_path": str(Path(targets_path).resolve()) if targets_path else None,
        "targets_reused": targets_path is not None,
        "notes": [],
    }

    # 1. Data preparation belongs to data_processing.py.
    rebuilt = None
    if offers_path is not None:
        offers = load_offers(offers_path)
        report["offers_inspection"] = inspect_data(offers, "power_price")
        rebuilt = build_targets(offers)
        report["all_afrr_rows_accepted"] = bool(offers.accepted.all())
        if not offers.accepted.all():
            report["notes"].append("Unexpected rejected aFRR bids found; only accepted bids define targets.")
        report["excluded_anticipated_rows"] = int((offers.is_anticipated | offers.auction_frequency.eq("weekly_anticipated")).sum())
    if targets_path is not None:
        raw_targets = pd.read_parquet(targets_path, engine="pyarrow")
        missing_flags = sorted({"auction_type", "is_anticipated"} - set(raw_targets.columns))
        if missing_flags:
            report["notes"].append(f"Missing target provenance fields {missing_flags}; input assumed to be prefiltered Track A targets.")
        targets = validate_targets(raw_targets)
        if rebuilt is not None:
            compare_targets(targets, rebuilt)
            report["targets_verified_against_bids"] = True
        else:
            report["notes"].append("Without raw offers, accepted-bid maxima cannot be independently verified.")
    else:
        targets = rebuilt
    report["targets_inspection"] = inspect_data(targets, "marginal_price")
    report["brief_auction_count_for_context_only"] = 5643
    report["date_range"] = [str(targets.date.min().date()), str(targets.date.max().date())]
    tied = targets.duplicated(["direction", "auction_frequency", "time_block", "gate_closure_time_utc"], keep=False)
    report["same_series_closure_tie_count"] = int(tied.sum())
    report["tie_policy"] = "Latest availability; ties use lexicographically greatest auction_id, preserving the teammate's rule."

    # 2. Keep ALL history, but request predictions only for the selected test rows.
    model = PersistenceBaseline().fit(targets)
    test_targets = select_test_auctions(targets, test_start, boundary)
    forecasts = model.predict_with_references(test_targets)

    # 3. Audit predictions before attaching actual prices and evaluating.
    check_references(forecasts, targets)
    diagnostics, metrics = evaluate_predictions(forecasts, test_targets, log_epsilon)
    report["reference_checks_passed"] = True
    report["test_auction_count"] = len(test_targets)
    report["missing_reference_count"] = int(forecasts.missing_reference.sum())
    report["no_test_auctions"] = test_targets.empty

    # 4. Submission data and evaluation data are separate files.
    destination.mkdir(parents=True, exist_ok=False)
    forecasts[["auction_id", "marginal_price_pred", "model"]].to_parquet(destination / "baseline_A.parquet", index=False)
    diagnostics.to_parquet(destination / "baseline_A_diagnostics.parquet", index=False)
    metrics.to_csv(destination / "baseline_A_metrics.csv", index=False)
    if targets_path is None:
        targets.to_parquet(destination / "targets.parquet", index=False)
    with (destination / "baseline_A_report.json").open("w", encoding="utf-8") as file:
        json.dump(report, file, indent=2, allow_nan=False)
    # Detailed metrics stay local; the console reports completion and coverage only.
    count = int(diagnostics.valid_prediction.sum())
    print(f"{report['data_kind']}: {count}/{len(test_targets)} finite predictions. Results: {destination}")
    return metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--offers", type=Path)
    parser.add_argument("--targets", type=Path)
    parser.add_argument("--output-dir", type=Path, default=Path("results/run_01"))
    parser.add_argument("--test-start", default="2025-01-01")
    parser.add_argument("--boundary", choices=["date", "gate_closure_time_utc"], default="date")
    parser.add_argument("--log-epsilon", type=float, default=0.0)
    parser.add_argument("--synthetic", action="store_true", help="Label a run on invented data.")
    args = parser.parse_args()
    try:
        run_pipeline(args.offers, args.targets, args.output_dir, args.test_start,
                     args.boundary, args.log_epsilon, args.synthetic)
    except (ValueError, FileNotFoundError, FileExistsError) as error:
        parser.exit(2, f"Baseline A stopped: {error}\n")


if __name__ == "__main__":
    main()
