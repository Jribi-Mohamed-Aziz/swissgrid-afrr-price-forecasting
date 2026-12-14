import json

import pandas as pd
import pytest

from src.data_processing import build_targets
from src.pipeline import run_pipeline


def test_full_pipeline_hive_outputs_reuse_and_overwrite_protection(tmp_path, offers):
    source = tmp_path / "offers"
    offers["year"] = pd.to_datetime(offers.date).dt.year
    offers.to_parquet(source, index=False, partition_cols=["auction_type", "year"])
    output = tmp_path / "first"
    metrics = run_pipeline(offers_path=source, output_dir=output, synthetic=True)
    predictions = pd.read_parquet(output / "baseline_A.parquet")
    diagnostics = pd.read_parquet(output / "baseline_A_diagnostics.parquet")
    report = json.loads((output / "baseline_A_report.json").read_text())
    assert predictions.columns.tolist() == ["auction_id", "marginal_price_pred", "model"]
    # The fixture's 13 auctions are all delivered in January 2025, so all are test rows;
    # only the first one has no earlier reference in its series.
    assert len(predictions) == len(diagnostics) == 13
    assert predictions.auction_id.is_unique
    assert predictions.model.eq("previous_price_baseline").all()
    assert report["data_kind"] == "SYNTHETIC" and report["reference_checks_passed"]
    assert metrics.iloc[-1].n_valid_predictions == 12
    assert metrics.iloc[-1].n_missing_reference == 1
    assert str(diagnostics.gate_closure_time_utc.dtype) == "datetime64[ns, UTC]"

    target_path = output / "targets.parquet"
    before = target_path.read_bytes()
    reused = tmp_path / "reused"
    run_pipeline(offers_path=source, targets_path=target_path, output_dir=reused, synthetic=True)
    assert before == target_path.read_bytes()
    assert not (reused / "targets.parquet").exists()
    pd.testing.assert_frame_equal(predictions, pd.read_parquet(reused / "baseline_A.parquet"))
    with pytest.raises(FileExistsError, match="never overwritten"):
        run_pipeline(offers_path=source, output_dir=output)


def test_minimal_targets_only_with_provenance_warning(tmp_path, offers):
    targets = build_targets(offers).drop(columns=["auction_type", "is_anticipated"])
    source = tmp_path / "targets.parquet"
    targets.to_parquet(source, index=False)
    output = tmp_path / "results"
    run_pipeline(targets_path=source, output_dir=output, synthetic=True)
    report = json.loads((output / "baseline_A_report.json").read_text())
    assert report["targets_reused"]
    assert any("provenance" in note for note in report["notes"])


def test_disagreement_between_existing_targets_and_bids(tmp_path, offers):
    targets = build_targets(offers)
    targets.loc[0, "marginal_price"] += 1
    offers_path, targets_path = tmp_path / "offers.parquet", tmp_path / "targets.parquet"
    offers.to_parquet(offers_path, index=False)
    targets.to_parquet(targets_path, index=False)
    with pytest.raises(ValueError, match="disagree"):
        run_pipeline(offers_path, targets_path, tmp_path / "output")
    assert not (tmp_path / "output").exists()


def test_no_input_is_not_fabricated(tmp_path):
    with pytest.raises(ValueError, match="Supply"):
        run_pipeline(output_dir=tmp_path / "output")
    assert not (tmp_path / "output").exists()
