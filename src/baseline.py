

import numpy as np
import pandas as pd

from .data_processing import (
    METADATA_COLUMNS, PUBLICATION_DELAY, SERIES_COLUMNS,
    build_targets, load_offers, normalize_metadata, validate_targets,
)


MODEL_NAME = "previous_price_baseline"
REFERENCE_COLUMNS = [
    "reference_auction_id", "reference_gate_closure_time_utc", "reference_available_at",
]


class PersistenceBaseline:
    """Copy the latest available marginal price from the same aFRR series."""

    def __init__(self, data_path=None):
        self.data_path = data_path
        self.delay = PUBLICATION_DELAY
        self.series_columns = SERIES_COLUMNS
        self.offers = None
        self.auctions = None
        self.history = None

    def load_data(self):
        """Read bid rows from offers/; useful when running directly from raw data."""
        if self.data_path is None:
            raise ValueError("Supply data_path or pass an auction table to fit().")
        self.offers = load_offers(self.data_path)
        return self.offers

    def preprocess(self):
        """Use the second teammate's shared validation and target construction."""
        if self.offers is None:
            self.load_data()
        self.auctions = build_targets(self.offers)
        return self.auctions

    def fit(self, auctions=None):
        """Store validated auction history; optionally reuse an existing target table.

        History may include test-period outcomes. Each prediction separately
        restricts availability, so later outcomes cannot inform earlier targets.
        """
        if auctions is not None:
            self.auctions = validate_targets(auctions)
        elif self.auctions is None:
            self.preprocess()
        else:
            self.auctions = validate_targets(self.auctions)
        # Preserve the teammate's deterministic ID ordering for closure ties.
        self.history = self.auctions.sort_values(["available_at", "auction_id"]).reset_index(drop=True)
        return self

    def predict(self, auctions):
        """Return an array of CHF/MW predictions, preserving input row order."""
        return self.predict_with_references(auctions).marginal_price_pred.to_numpy()

    def predict_with_references(self, auctions):
        """Return predictions with their historical source, without target prices.

        This uses the same loop as the teammate's predict() method. Keeping the
        chosen ID and timestamps makes the output inspectable and testable.
        """
        if self.history is None:
            raise RuntimeError("Call fit() before prediction.")
        if "auction_type" in auctions and not auctions.auction_type.eq("aFRR").fillna(False).all():
            raise ValueError("This baseline predicts aFRR only.")
        targets = normalize_metadata(auctions[METADATA_COLUMNS])
        if targets.auction_id.duplicated().any():
            raise ValueError("Duplicate target auction_id.")
        records = []

        for _, auction in targets.iterrows():
            # Step 1: results must be published by this auction's closure.
            history = self.history.loc[self.history.available_at <= auction.gate_closure_time_utc]

            # Step 2: do not mix directions, frequencies, or blocks.
            for column in self.series_columns:
                history = history.loc[history[column] == auction[column]]

            # Step 3: copy the latest eligible price, or honestly leave it unknown.
            record = {
                "marginal_price_pred": np.nan,
                "reference_auction_id": None,
                "reference_gate_closure_time_utc": pd.NaT,
                "reference_available_at": pd.NaT,
            }
            if not history.empty:
                reference = history.iloc[-1]
                record = {
                    "marginal_price_pred": reference.marginal_price,
                    "reference_auction_id": reference.auction_id,
                    "reference_gate_closure_time_utc": reference.gate_closure_time_utc,
                    "reference_available_at": reference.available_at,
                }
            records.append(record)

        predictions = pd.DataFrame(records, columns=["marginal_price_pred", *REFERENCE_COLUMNS])
        predictions["marginal_price_pred"] = predictions.marginal_price_pred.astype(float)
        for column in REFERENCE_COLUMNS[1:]:
            predictions[column] = pd.to_datetime(predictions[column], utc=True)
        result = pd.concat([targets.reset_index(drop=True), predictions], axis=1)
        result["missing_reference"] = result.reference_auction_id.isna()
        result["model"] = MODEL_NAME
        return result

    def run(self):
        """Load, prepare, and forecast all auctions; evaluation stays separate."""
        self.load_data()
        self.preprocess()
        self.fit()
        predictions = self.predict_with_references(self.auctions)
        # Actual prices are attached only after prediction for diagnostic use.
        return predictions.merge(
            self.auctions[["auction_id", "marginal_price"]],
            on="auction_id", how="left", validate="one_to_one",
        )
