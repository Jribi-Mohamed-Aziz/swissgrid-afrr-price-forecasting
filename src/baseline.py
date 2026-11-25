"""
CS-433 ML4Science Project
Forecasting the marginal price of Swissgrid control-power auctions.

Track A: aFRR

Persistence baseline:
Predict the marginal price of an auction using the most recent
available marginal price from the same auction series.

This module handles data loading, preprocessing and forecasting.
Evaluation is performed separately.
"""

import pandas as pd
import numpy as np


class PersistenceBaseline:
    """
    Persistence baseline for aFRR marginal price forecasting.
    """

    def __init__(self, data_path):
        """
        Initialize the baseline model.

        Parameters
        ----------
        data_path : str
            Path to the directory containing the Parquet dataset.
        """

        self.data_path = data_path

        # Auction results are considered available two hours
        # after gate closure, as required by the project.
        self.delay = pd.Timedelta(hours=2)

        # Characteristics defining an auction series.
        # Product matching is implicit because we only load aFRR.
        self.series_columns = [
            "direction",
            "auction_frequency",
            "time_block"
        ]

        self.offers = None
        self.auctions = None
        self.history = None

    # ========================================================
    # 1. DATA LOADING
    # ========================================================

    def load_data(self):
        """
        Load the aFRR auction offers from the Parquet dataset.

        Each row represents an individual published bid.
        """

        self.offers = pd.read_parquet(
            self.data_path,
            filters=[("auction_type", "==", "aFRR")]
        )

        return self.offers

    # ========================================================
    # 2. DATA PREPROCESSING
    # ========================================================

    def preprocess(self):
        """
        Remove anticipated auctions and construct an auction-level
        dataset containing one row per auction.
        """

        if self.offers is None:
            self.load_data()

        offers = self.offers.copy()

        # Remove anticipated auctions.
        # Only regular daily and weekly auctions are in scope.
        offers = offers[
            (offers["auction_frequency"].isin(["daily", "weekly"]))
            & (~offers["is_anticipated"])
        ].copy()

        # ----------------------------------------------------
        # 2.1 Compute the marginal price
        # ----------------------------------------------------

        # The marginal price is the highest price among
        # the accepted offers of an auction.
        marginal_prices = (
            offers[offers["accepted"]]
            .groupby("auction_id")["power_price"]
            .max()
            .reset_index(name="marginal_price")
        )

        # ----------------------------------------------------
        # 2.2 Extract auction characteristics
        # ----------------------------------------------------

        # Multiple bids can belong to the same auction.
        # Group by auction_id to obtain one row per auction.
        auction_info = (
            offers.groupby("auction_id")
            .agg(
                date=("date", "first"),
                direction=("direction", "first"),
                auction_frequency=("auction_frequency", "first"),
                time_block=("time_block", "first"),
                gate_closure_time_utc=(
                    "gate_closure_time_utc", "first"
                )
            )
            .reset_index()
        )

        # ----------------------------------------------------
        # 2.3 Merge auction information and marginal prices
        # ----------------------------------------------------

        auctions = auction_info.merge(
            marginal_prices,
            on="auction_id",
            how="inner",
            validate="one_to_one"
        )

        # Convert the delivery date to datetime.
        auctions["date"] = pd.to_datetime(auctions["date"])

        # Convert gate closure timestamps to UTC.
        auctions["gate_closure_time_utc"] = pd.to_datetime(
            auctions["gate_closure_time_utc"],
            utc=True
        )

        # Weekly auctions do not have a four-hour time block.
        # Normalize missing time blocks to empty strings.
        auctions["time_block"] = (
            auctions["time_block"].fillna("")
        )

        # Calculate when each auction result becomes available.
        auctions["available_at"] = (
            auctions["gate_closure_time_utc"] + self.delay
        )

        # Sort auctions chronologically.
        self.auctions = auctions.sort_values(
            ["gate_closure_time_utc", "auction_id"]
        ).reset_index(drop=True)

        return self.auctions

    # ========================================================
    # 3. FIT THE BASELINE
    # ========================================================

    def fit(self):
        """
        Prepare historical auction results.

        The persistence baseline does not learn numerical
        parameters. It stores historical marginal prices
        and their availability timestamps.
        """

        if self.auctions is None:
            self.preprocess()

        # Sort by result availability.
        # This allows us to retrieve the latest available result.
        self.history = self.auctions.sort_values(
            ["available_at", "auction_id"]
        ).reset_index(drop=True)

        return self

    # ========================================================
    # 4. GENERATE PREDICTIONS
    # ========================================================

    def predict(self, auctions):
        """
        Predict the marginal price of each requested auction.

        A historical auction can be used only if it belongs
        to the same series and its result was already available
        at the current auction's gate closure.

        Parameters
        ----------
        auctions : pd.DataFrame
            Auction-level data for which predictions are required.

        Returns
        -------
        np.ndarray
            Predicted marginal prices in the original input order.
        """

        if self.history is None:
            raise RuntimeError(
                "The baseline must be fitted before prediction."
            )

        auctions = auctions.copy()

        # Ensure consistent timestamp formatting.
        auctions["gate_closure_time_utc"] = pd.to_datetime(
            auctions["gate_closure_time_utc"],
            utc=True
        )

        # Handle empty time blocks for weekly auctions.
        auctions["time_block"] = (
            auctions["time_block"].fillna("")
        )

        predictions = []

        # Generate one prediction per auction.
        for _, auction in auctions.iterrows():

            # ------------------------------------------------
            # 4.1 Prevent data leakage
            # ------------------------------------------------

            # Only use historical results that were available
            # at the current auction's gate closure.
            history = self.history[
                self.history["available_at"]
                <= auction["gate_closure_time_utc"]
            ]

            # ------------------------------------------------
            # 4.2 Select auctions from the same series
            # ------------------------------------------------

            # Match direction, frequency and time block.
            for column in self.series_columns:

                history = history[
                    history[column] == auction[column]
                ]

            # ------------------------------------------------
            # 4.3 Generate the persistence prediction
            # ------------------------------------------------

            if history.empty:

                # No comparable historical auction is available.
                prediction = np.nan

            else:

                # History is already sorted by availability.
                # The last row is the most recent available
                # comparable auction.
                last_auction = history.iloc[-1]

                # Use its marginal price as the prediction.
                prediction = last_auction["marginal_price"]

            predictions.append(prediction)

        return np.array(predictions, dtype=float)

    # ========================================================
    # 5. COMPLETE BASELINE PIPELINE
    # ========================================================

    def run(self):
        """
        Execute the complete baseline pipeline:

        1. Load the aFRR dataset.
        2. Preprocess the offers.
        3. Prepare historical auction results.
        4. Generate persistence predictions.

        Returns
        -------
        pd.DataFrame
            Auction-level dataset containing actual and predicted
            marginal prices.

        No test-period selection or evaluation is performed.
        """

        self.load_data()
        self.preprocess()
        self.fit()

        results = self.auctions.copy()

        # Generate predictions for all auctions.
        results["marginal_price_pred"] = self.predict(results)

        # Identify the forecasting method.
        results["model"] = "persistence_baseline"

        return results