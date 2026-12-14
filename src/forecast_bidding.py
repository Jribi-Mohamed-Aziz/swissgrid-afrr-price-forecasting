import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from .bidding.experiment import git_commit, load_config, period_mask, weekly_bootstrap
from .bidding.market import accepted_volume, build_market
from .data_processing import load_offers

REFERENCES = {"last_price": "last", "forecast_p50": "p50", "forecast_p10": "p10"}
RL_AGENT = "linear_q_agent"


def daily_table(market, forecasts):
    """Daily auctions with their order book, last price and model quantiles."""
    gbm = forecasts[forecasts.model.eq("gbm_quantile")].set_index("auction_id")
    last = forecasts[forecasts.model.eq("previous_price_baseline")].set_index("auction_id").marginal_price_pred
    table = market[market.auction_frequency.eq("daily")].set_index("auction_id")
    table = table.join(gbm[["marginal_price_pred", "marginal_price_p10"]].rename(
        columns={"marginal_price_pred": "p50", "marginal_price_p10": "p10"}), how="inner")
    return table.join(last.rename("last"), how="inner").dropna(subset=["last", "p50", "p10"]).reset_index()


def simulate(table, reference, markup, volume, rule, ties):
    """Per-auction decisions of the rule 'bid markup x reference'."""
    prices = markup * table[reference].to_numpy()
    accepted = np.array([accepted_volume(p, volume, bp, bv, rule, ties)
                         for p, bp, bv in zip(prices, table.book_prices, table.book_volumes)])
    return pd.DataFrame({"auction_id": table.auction_id, "date": table.date, "direction": table.direction,
                         "bid_price": prices, "accepted_mw": accepted,
                         "revenue_chf": np.where(accepted > 0, prices * accepted, 0.0)})


def run(rl_config, forecasts, offers, rl_decisions, output_dir, verbose=True):
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"{destination} exists; results are never overwritten.")
    log = print if verbose else (lambda *a, **k: None)
    split, supplier, sim = rl_config["split"], rl_config["supplier"], rl_config["simulator"]
    market = build_market(offers)
    table = daily_table(market, forecasts)
    validation = table[period_mask(table, split["validation_start"], split["test_start"])]
    test = table[period_mask(table, split["test_start"], split.get("test_end"))]
    args = (supplier["bid_volume_mw"], sim["rule"], sim["ties"])

    rows, chosen = [], {}
    for family, column in REFERENCES.items():
        for m in rl_config["markups"]:
            rows.append({"family": family, "markup": m,
                         "validation_revenue_chf": simulate(validation, column, m, *args).revenue_chf.sum(),
                         "test_revenue_chf": simulate(test, column, m, *args).revenue_chf.sum()})
        family_rows = [r for r in rows if r["family"] == family]
        chosen[family] = max(family_rows, key=lambda r: r["validation_revenue_chf"])["markup"]
        log(f"{family}: markup chosen on validation = {chosen[family]}")
    grid = pd.DataFrame(rows)
    best_validation = grid.loc[grid.groupby("family").validation_revenue_chf.idxmax()]
    best_family = best_validation.loc[best_validation.validation_revenue_chf.idxmax(), "family"]
    log(f"best family on validation: {best_family}")

    decisions = []
    for family, m in chosen.items():
        d = simulate(test, REFERENCES[family], m, *args)
        decisions.append(d.assign(policy=f"{family}_x{m:.2f}", seed=np.nan))
    for policy in ([f"{family}_x1.00" for family in ("last_price", "forecast_p50")]):
        family = policy.rsplit("_x", 1)[0]
        if chosen[family] != 1.0:
            decisions.append(simulate(test, REFERENCES[family], 1.0, *args).assign(policy=policy, seed=np.nan))
    agent = rl_decisions[rl_decisions.policy.eq(RL_AGENT) & rl_decisions.auction_id.isin(test.auction_id)]
    if agent.auction_id.nunique() != len(test):
        raise ValueError("The RL decisions do not cover the same test auctions.")
    decisions.append(agent[["auction_id", "date", "direction", "bid_price", "accepted_mw", "revenue_chf", "seed"]]
                     .assign(policy=RL_AGENT))
    decisions = pd.concat(decisions, ignore_index=True)

    summary = (decisions.groupby(["policy", "seed"], dropna=False)
               .agg(revenue_chf=("revenue_chf", "sum"), acceptance_rate=("accepted_mw", lambda v: float((v > 0).mean())))
               .groupby("policy").agg(revenue_chf=("revenue_chf", "mean"), revenue_chf_std=("revenue_chf", "std"),
                                      acceptance_rate=("acceptance_rate", "mean"))
               .sort_values("revenue_chf", ascending=False).reset_index())
    best_forecast = f"{best_family}_x{chosen[best_family]:.2f}"
    best_last = f"last_price_x{chosen['last_price']:.2f}"
    comparisons = pd.DataFrame([weekly_bootstrap(decisions, best_forecast, best_last),
                                weekly_bootstrap(decisions, best_forecast, RL_AGENT),
                                *[weekly_bootstrap(decisions, f"{family}_x{chosen[family]:.2f}", best_last)
                                  for family in ("forecast_p50", "forecast_p10") if family != best_family]])

    destination.mkdir(parents=True)
    grid.to_csv(destination / "markup_grid.csv", index=False)
    decisions.to_parquet(destination / "test_decisions.parquet", index=False)
    summary.to_csv(destination / "test_summary.csv", index=False)
    comparisons.to_csv(destination / "test_comparisons.csv", index=False)
    report = {"rl_config": rl_config["name"], "git_commit": git_commit(), "chosen_markups": chosen, "best_family_validation": best_family,
              "rule_chosen_on_validation": best_forecast,
              "n_validation_auctions": int(len(validation)), "n_test_auctions": int(len(test)),
              "note": "Simulated revenues; markups chosen on validation only; forecasts are out-of-sample walk-forward."}
    (destination / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log(summary.round(3).to_string())
    log(comparisons.round(3).to_string())
    return summary, comparisons


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--rl-config", type=Path, required=True)
    parser.add_argument("--forecast", type=Path, required=True)
    parser.add_argument("--rl-decisions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    args = parser.parse_args()
    config = load_config(args.rl_config)
    run(config, pd.read_parquet(args.forecast), load_offers(config["offers_path"]),
        pd.read_parquet(args.rl_decisions), args.output_dir)


if __name__ == "__main__":
    main()
