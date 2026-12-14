import argparse
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd

from ..data_processing import load_offers
from .environment import BiddingEnv
from .features import FEATURE_FAMILIES, build_features
from .market import build_market
from .policies import EmpiricalBestMarkup, FixedMarkup, LinearQAgent, Scaler


class HindsightOracle:
    """Bids exactly the (future) marginal price. Upper bound only, NOT a strategy.
    Always replayed with favourable ties: with unfavourable ties a bid AT the
    marginal price would lose by definition and the 'bound' would be 0."""
    name = "hindsight_oracle"

    def __init__(self, env):
        self.prices = env.market.marginal_price.to_numpy(float)

    def act(self, obs, explore=False):
        return self.prices[obs.index]


def load_config(path):
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def period_mask(market, start, end):
    """Rows whose delivery date is in [start, end)."""
    date = pd.to_datetime(market.date)
    mask = date >= pd.Timestamp(start)
    if end is not None:
        mask &= date < pd.Timestamp(end)
    return mask.to_numpy()


def make_env(market, features, mask, columns, config, **overrides):
    supplier = {**config["supplier"], **{k: v for k, v in overrides.items() if k in config["supplier"]}}
    simulator = {**config["simulator"], **{k: v for k, v in overrides.items() if k in config["simulator"]}}
    capacity = supplier["capacity_mw"]
    if "bid_volume_mw" in overrides:  # volume sensitivity: capacity follows the bid size
        capacity = {d: overrides["bid_volume_mw"] for d in capacity}
    return BiddingEnv(market.loc[mask].reset_index(drop=True), features.loc[mask].reset_index(drop=True),
                      columns, capacity_mw=capacity, bid_volume_mw=supplier["bid_volume_mw"],
                      min_bid_mw=supplier["min_bid_mw"], shared_up_down=supplier["shared_up_down"],
                      rule=simulator["rule"], ties=simulator["ties"])


def run_episode(env, policy, learn=False):
    """One chronological pass. When learning, an outcome updates the agent only once
    it is revealed (available_at <= closure of the auction being decided)."""
    obs, pending, rows = env.reset(), [], []
    while not env.done:
        if learn:
            now = env.closure[env.t]
            ready = [p for p in pending if p[0] <= now]
            pending = [p for p in pending if p[0] > now]
            for _, phi, action, target, weight in ready:
                policy.update(phi, action, target, weight)
        price = policy.act(obs, explore=learn)
        if learn and price is not None:
            phi, action = policy.features(obs), policy.last_action
        result = env.step(price)
        if learn and result.offered_mw > 0:
            at_stake = obs.ref_price * result.offered_mw
            target = result.revenue_chf / at_stake
            pending.append((result.reveal_at, phi, action, target, policy.sample_weight(at_stake)))
        rows.append((result.index, result.bid_price, result.offered_mw, result.accepted_mw,
                     result.revenue_chf, obs.ref_price))
        obs = None if env.done else env.observe()
    if learn:  # end of the training period: remaining outcomes are in the past
        for _, phi, action, target, weight in pending:
            policy.update(phi, action, target, weight)
    out = pd.DataFrame(rows, columns=["row", "bid_price", "offered_mw", "accepted_mw", "revenue_chf", "ref_price"])
    meta = env.market.loc[out.row, ["auction_id", "date", "direction", "auction_frequency",
                                    "time_block", "marginal_price"]].reset_index(drop=True)
    return pd.concat([meta, out.drop(columns="row")], axis=1)


def candidates(config):
    """Agent settings compared on validation. Without a 'search' block: one candidate
    per feature set, with the values of 'agent'."""
    agent, search = config["agent"], config.get("search", {})
    for set_name in config["feature_sets"]:
        for lr in search.get("learning_rate", [agent["learning_rate"]]):
            for weighting in search.get("reward_weighting", [agent.get("reward_weighting", "none")]):
                yield {"feature_set": set_name, "learning_rate": lr, "reward_weighting": weighting}


def train_agent(env, columns, config, seed, candidate=None, stop_after=None, eval_env=None, capacity=None):
    """Train on `env`. Schedules always span config['agent']['epochs'] epochs; with
    `stop_after` training stops early (same schedule), with `eval_env` the frozen agent
    is scored after every epoch. Returns (agent, list of per-epoch validation revenues)."""
    params = {**config["agent"], **(candidate or {})}
    static_cols = [c for c in columns if c not in FEATURE_FAMILIES["agent"]]
    scaler = Scaler(columns, env.static, static_cols)
    known = np.isfinite(env.ref_price)
    agent = LinearQAgent(config["markups"], len(columns), scaler, seed=seed,
                         learning_rate=params["learning_rate"], l2=params["l2"],
                         epsilon_start=params["epsilon_start"], epsilon_end=params["epsilon_end"],
                         lr_end_ratio=params.get("lr_end_ratio", 1.0),
                         reward_weighting=params.get("reward_weighting", "none"),
                         weight_scale=float(np.mean(env.ref_price[known]) * env.bid_volume_mw),
                         weight_clip=params.get("weight_clip", 5.0))
    epochs = params["epochs"]
    curve = []
    for epoch in range(epochs if stop_after is None else stop_after):
        agent.set_progress(epoch / max(1, epochs - 1))
        run_episode(env, agent, learn=True)
        if eval_env is not None:
            curve.append(run_episode(eval_env, agent).revenue_chf.sum())
    return agent, curve


def weekly_bootstrap(decisions, policy_a, policy_b, n_resamples=5000, seed=0):
    """Paired block bootstrap of the revenue difference A - B on the same auctions.

    Auctions of the same week share market conditions, so weeks (not auctions) are
    resampled. For a multi-seed agent the per-auction revenue is averaged over seeds
    (seed variability is reported separately). Returns the observed total difference,
    a 95 % interval and the share of resamples in which A earns more than B.
    """
    def weekly(policy):
        d = decisions[decisions.policy.eq(policy)]
        per_auction = d.groupby(["auction_id", "date"]).revenue_chf.mean().reset_index()
        week = pd.to_datetime(per_auction.date).dt.to_period("W-SUN")
        return per_auction.groupby(week).revenue_chf.sum()
    diff = (weekly(policy_a) - weekly(policy_b)).dropna().to_numpy()
    rng = np.random.default_rng(seed)
    totals = diff[rng.integers(0, len(diff), size=(n_resamples, len(diff)))].sum(axis=1)
    return {"policy_a": policy_a, "policy_b": policy_b, "n_weeks": len(diff),
            "difference_chf": float(diff.sum()), "ci95_low_chf": float(np.quantile(totals, 0.025)),
            "ci95_high_chf": float(np.quantile(totals, 0.975)), "share_resamples_a_better": float(np.mean(totals > 0))}


def summarise(decisions, capacity_mw):
    """Economic metrics of one policy run."""
    bids = decisions.offered_mw > 0
    return {
        "revenue_chf": float(decisions.revenue_chf.sum()),
        "n_auctions": int(len(decisions)),
        "n_bids": int(bids.sum()),
        "acceptance_rate": float((decisions.accepted_mw[bids] > 0).mean()) if bids.any() else np.nan,
        "offered_mw": float(decisions.offered_mw.sum()),
        "accepted_mw": float(decisions.accepted_mw.sum()),
        "volume_acceptance": float(decisions.accepted_mw.sum() / decisions.offered_mw.sum()) if bids.any() else np.nan,
        "capacity_utilisation": float(decisions.accepted_mw.sum() / (capacity_mw * len(decisions))),
        "mean_markup": float((decisions.bid_price / decisions.ref_price)[bids].mean()) if bids.any() else np.nan,
    }


def evaluate(env, policy, label, seed=None, capacity_mw=None):
    decisions = run_episode(env, policy, learn=False)
    decisions.insert(0, "policy", label)
    decisions.insert(1, "seed", -1 if seed is None else seed)
    return decisions, {"policy": label, "seed": seed, **summarise(decisions, capacity_mw)}


def git_commit():
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return None


def run_experiment(config, output_dir, offers=None, offers_path=None, verbose=True):
    destination = Path(output_dir)
    if destination.exists():
        raise FileExistsError(f"{destination} exists; results are never overwritten.")
    log = print if verbose else (lambda *a, **k: None)
    offers = load_offers(offers_path or config["offers_path"]) if offers is None else offers

    market_all = build_market(offers)
    features_all = build_features(market_all, config["markups"], config["empirical_window"])
    keep = market_all.auction_frequency.isin(config["products"]).to_numpy()
    market, features = market_all.loc[keep].reset_index(drop=True), features_all.loc[keep].reset_index(drop=True)

    split = config["split"]
    train = period_mask(market, split["train_start"], split["validation_start"])
    valid = period_mask(market, split["validation_start"], split["test_start"])
    test = period_mask(market, split["test_start"], split.get("test_end"))
    trainval = train | valid
    if not (train.any() and valid.any() and test.any()):
        raise ValueError("Each period must contain auctions.")
    capacity = config["supplier"]["bid_volume_mw"]
    all_columns = [c for fam in FEATURE_FAMILIES.values() for c in fam]
    periods = {name: {"n_auctions": int(m.sum()),
                      "first_delivery": str(pd.to_datetime(market.date[m]).min().date()),
                      "last_delivery": str(pd.to_datetime(market.date[m]).max().date())}
               for name, m in [("train", train), ("validation", valid), ("test", test)]}
    log(f"Periods: {periods}")

    # 1. Validation: candidates x seeds (x epochs), and the fixed-markup grid.
    select_epochs = config["agent"].get("select_epochs", False)
    max_epochs = config["agent"]["epochs"]
    validation, curves = [], []
    for k, candidate in enumerate(candidates(config)):
        columns = [c for fam in config["feature_sets"][candidate["feature_set"]] for c in FEATURE_FAMILIES[fam]]
        train_env = make_env(market, features, train, columns, config)
        valid_env = make_env(market, features, valid, columns, config)
        for seed in config["seeds"]:
            agent, curve = train_agent(train_env, columns, config, seed, candidate,
                                       eval_env=valid_env if select_epochs else None)
            curves += [{"candidate": k, **candidate, "seed": seed, "epoch": e + 1, "revenue_chf": v}
                       for e, v in enumerate(curve)]
            _, row = evaluate(valid_env, agent, "linear_q_agent", seed, capacity)
            validation.append({"candidate": k, **candidate, "epochs": max_epochs, **row})
        mean = np.mean([r["revenue_chf"] for r in validation if r.get("candidate") == k])
        log(f"validation {candidate}: mean revenue after {max_epochs} epochs {mean:,.0f} CHF")
    valid_env = make_env(market, features, valid, all_columns, config)
    for policy in [*(FixedMarkup(m) for m in config["markups"]), EmpiricalBestMarkup()]:
        _, row = evaluate(valid_env, policy, policy.name, capacity_mw=capacity)
        validation.append({"feature_set": None, **row})
    oracle_env = make_env(market, features, valid, all_columns, config, ties="favourable")
    validation.append({"feature_set": None, **evaluate(oracle_env, HindsightOracle(oracle_env),
                                                       HindsightOracle.name, capacity_mw=capacity)[1]})
    validation = pd.DataFrame(validation)

    agents_val = validation[validation.policy.eq("linear_q_agent")]
    by_set = agents_val.groupby("feature_set").revenue_chf.agg(["mean", "std"])
    curves = pd.DataFrame(curves)
    if select_epochs:  # best (candidate, epoch) by mean validation revenue over seeds
        table = curves.groupby(["candidate", "epoch"]).revenue_chf.agg(["mean", "std"]).reset_index()
    else:
        table = agents_val.groupby(["candidate", "epochs"]).revenue_chf.agg(["mean", "std"]).reset_index()
        table = table.rename(columns={"epochs": "epoch"})
    best = table.loc[table["mean"].idxmax()]
    chosen = next(c for k, c in enumerate(candidates(config)) if k == int(best.candidate))
    chosen_epochs = int(best.epoch)
    chosen_set = chosen["feature_set"]
    fixed = validation[validation.policy.str.startswith(("fixed_markup", "last_price"))]
    tuned_markup = float(config["markups"][int(np.argmax(
        [fixed.loc[fixed.policy.eq(FixedMarkup(m).name), "revenue_chf"].iloc[0] for m in config["markups"]]))])
    log(f"chosen agent: {chosen}, {chosen_epochs} epochs (validation {best['mean']:,.0f} CHF); "
        f"tuned fixed markup: {tuned_markup}")

    # 2. Final training on train+validation, frozen evaluation on test.
    columns = [c for fam in config["feature_sets"][chosen_set] for c in FEATURE_FAMILIES[fam]]
    trainval_env = make_env(market, features, trainval, columns, config)
    test_env = make_env(market, features, test, columns, config)
    agents = {seed: train_agent(trainval_env, columns, config, seed, chosen, stop_after=chosen_epochs)[0]
              for seed in config["seeds"]}
    comparators = [FixedMarkup(1.0), FixedMarkup(tuned_markup), EmpiricalBestMarkup()]
    comparators[1].name = f"tuned_fixed_markup_{tuned_markup:.2f}"
    decisions, results = [], []
    for seed, agent in agents.items():
        d, r = evaluate(test_env, agent, "linear_q_agent", seed, capacity)
        decisions.append(d), results.append(r)
    for policy in comparators:
        d, r = evaluate(test_env, policy, policy.name, capacity_mw=capacity)
        decisions.append(d), results.append(r)
    oracle_env = make_env(market, features, test, columns, config, ties="favourable")
    d, r = evaluate(oracle_env, HindsightOracle(oracle_env), HindsightOracle.name, capacity_mw=capacity)
    decisions.append(d), results.append(r)
    decisions, results = pd.concat(decisions, ignore_index=True), pd.DataFrame(results)
    oracle = results.loc[results.policy.eq("hindsight_oracle"), "revenue_chf"].iloc[0]
    results["share_of_oracle"] = results.revenue_chf / oracle
    comparisons = pd.DataFrame([weekly_bootstrap(decisions, "linear_q_agent", c.name) for c in comparators]
                               + [weekly_bootstrap(decisions, comparators[1].name, comparators[0].name)])

    # 3. Sensitivity of the frozen policies to simulator assumptions.
    sensitivity = []
    for variant in config["sensitivity"]:
        env = make_env(market, features, test, columns, config, **variant)
        cap = variant.get("bid_volume_mw", capacity)
        for seed, agent in agents.items():
            sensitivity.append({**variant, **evaluate(env, agent, "linear_q_agent", seed, cap)[1]})
        for policy in comparators:
            sensitivity.append({**variant, **evaluate(env, policy, policy.name, capacity_mw=cap)[1]})
        oracle_env = make_env(market, features, test, columns, config, **{**variant, "ties": "favourable"})
        sensitivity.append({**variant, **evaluate(oracle_env, HindsightOracle(oracle_env),
                                                  HindsightOracle.name, capacity_mw=cap)[1]})
    sensitivity = pd.DataFrame(sensitivity)

    # 4. Save everything needed to audit and reproduce the run.
    destination.mkdir(parents=True)
    decisions["month"] = pd.to_datetime(decisions.date).dt.to_period("M").astype(str)
    decisions.to_parquet(destination / "test_decisions.parquet", index=False)
    results.to_csv(destination / "test_summary.csv", index=False)
    validation.to_csv(destination / "validation_summary.csv", index=False)
    if not curves.empty:
        curves.to_csv(destination / "validation_curves.csv", index=False)
    comparisons.to_csv(destination / "test_comparisons.csv", index=False)
    sensitivity.to_csv(destination / "test_sensitivity.csv", index=False)
    group = ["policy", "seed"]
    decisions.groupby([*group, "month"]).revenue_chf.sum().reset_index().to_csv(
        destination / "test_revenue_by_month.csv", index=False)
    decisions.groupby([*group, "direction", "time_block"]).agg(
        revenue_chf=("revenue_chf", "sum"), accepted_mw=("accepted_mw", "sum")).reset_index().to_csv(
        destination / "test_revenue_by_product.csv", index=False)
    weights = {seed: pd.DataFrame(a.weights, index=[f"m={m:g}" for m in a.markups],
                                  columns=["bias", *columns]) for seed, a in agents.items()}
    pd.concat(weights, names=["seed", "action"]).to_csv(destination / "agent_weights.csv")
    report = {"config": config, "git_commit": git_commit(), "periods": periods,
              "chosen_feature_set": chosen_set, "chosen_agent": chosen, "chosen_epochs": chosen_epochs,
              "chosen_validation_mean_chf": float(best["mean"]), "tuned_fixed_markup": tuned_markup,
              "validation_by_feature_set": by_set.reset_index().to_dict("records"),
              "note": "Simulated revenues (historical replay, exogenous market); see README.md."}
    (destination / "report.json").write_text(json.dumps(report, indent=2, default=str), encoding="utf-8")
    log(results.groupby("policy").revenue_chf.agg(["mean", "std", "count"]).to_string())
    log(comparisons.round(3).to_string())
    return results


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--offers", type=Path, help="Overrides offers_path from the config.")
    args = parser.parse_args()
    run_experiment(load_config(args.config), args.output_dir, offers_path=args.offers)


if __name__ == "__main__":
    main()
