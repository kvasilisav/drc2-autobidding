"""Fit hourly curves on train, audit stock TA-PID and select on validation."""
import json
import os
import subprocess
import time

import numpy as np
import pandas as pd

import run_bat_baselines as base
from run_bat_smoke import ROOT, BAT, TAPIDBidder, replay
from simulator.simulation.utils import price2bin, bin2price

OUT = ROOT / "results/tuning"
GRID = (1., .5, 2., .25, 4.)
MIN_WINDOWS = 100
COST, REWARD = "AuctionWinBidSurplus", "AuctionClicksSurplus"
KEY = "campaign_id"


def fit(train):
    data = train.copy()
    data["hour"] = data.period.astype("int64") // 3600 % 24
    counts = data.drop_duplicates([KEY, "period"]).groupby("hour").size().reindex(range(24), fill_value=0)
    bins = np.sort(data.contact_price_bin.unique())
    if not np.all(np.isfinite(bins)) or bins.min() <= -1000:
        raise ValueError("Check price bins and BAT skip action")
    # Keep one executable price per distinct train threshold.
    offers = {}
    for b in bins:
        for delta in (0., .001, -.001, .49, -.49, .99):
            bid = float(bin2price(float(b) + delta))
            if np.isfinite(bid) and bid > 0:
                cut = price2bin(bid)
                pos = int(bins.searchsorted(cut, side="right"))
                if pos:
                    offers[pos] = min(bid, offers.get(pos, np.inf))
    if not offers:
        raise ValueError("No feasible price in train")
    positions = sorted(offers)
    prices = np.array([0.] + [offers[i] for i in positions])
    rare = counts.to_numpy() < MIN_WINDOWS
    curves = []
    scales = []
    for metric in (COST, REWARD):
        by_bin = data.groupby(["hour","contact_price_bin"])[metric].sum().unstack(fill_value=0)
        totals = by_bin.reindex(index=range(24), columns=bins, fill_value=0).to_numpy().cumsum(axis=1)
        pooled = totals.sum(axis=0) / counts.sum()
        means = totals / np.maximum(counts.to_numpy()[:, None], 1)
        means[rare] = pooled
        scale = float(pooled[-1])
        if not np.isfinite(scale) or scale <= 0:
            raise ValueError(metric)
        curves.append(np.column_stack([np.zeros(24), means[:, np.array(positions)-1]]) / scale)
        scales.append(scale)
    # Expected click volume at full coverage is the traffic proxy.
    traffic = data.groupby("hour")[REWARD].sum().reindex(range(24), fill_value=0).to_numpy()
    traffic = traffic / traffic.sum()
    meta = dict(cost_scale=scales[0], click_scale=scales[1], bins=len(bins),
                actions=len(prices), min_bin=float(bins[0]), max_bin=float(bins[-1]),
                max_reached_bin=float(price2bin(prices[-1])), min_windows=MIN_WINDOWS,
                fallback_hours=np.flatnonzero(rare).tolist(), traffic=traffic.tolist())
    return prices, *curves, traffic, scales[0], rare, meta


class Dual:
    def __init__(self, model, factor):
        self.prices, self.cost, self.reward, self.traffic, self.scale, self.rare, _ = model
        self.factor = factor
        self.lam = 1.
        self.fallback = 0

    def place_bid(self, bidding_input_params, history):
        p = bidding_input_params
        t = len(history.rows)
        h = int(p["curr_time"] // 3600 % 24)
        if t == 0:
            windows = np.arange(p["curr_time"], p["campaign_end_time"], 3600, dtype=int)
            weights = self.traffic[windows // 3600 % 24]
            self.targets = p["initial_balance"] * weights / weights.sum()
            self.step = self.factor / np.sqrt(len(windows))
        else:
            spent = p["prev_balance"] - p["balance"]
            self.lam = max(0., self.lam + self.step * (spent - self.targets[t-1]) / self.scale)
        self.fallback += int(self.rare[h])
        scores = self.reward[h] - self.lam * self.cost[h]
        return float(self.prices[np.argmax(scores)])


def run(row, stats, factor, model, method):
    def factory(params):
        if method == "Dual":
            obj = Dual(model, factor)
        else:
            gains = {k: v * factor for k,v in TAPIDBidder.default_params["k_dict"].items()}
            obj = TAPIDBidder(dict(params, k_dict=gains))
        factory.obj = obj
        return obj
    np.random.seed(42)
    result = replay(method, factory, row, stats.copy())
    result.update(campaign_id=int(row.campaign_id), factor=factor,
                  fallback=getattr(factory.obj, "fallback", 0))
    if not np.isfinite([result["spend"], result["clicks"]]).all() or not (
            -1e-8 <= result["spend"] <= result["budget"] + 1e-8):
        raise ValueError(result)
    return result


def audit(row, stats, case, ref):
    # Reconstruct realized step totals using the same VCG threshold as BAT.
    bids = []
    class Logged(TAPIDBidder):
        def place_bid(self, bidding_input_params, history):
            bid = super().place_bid(bidding_input_params, history)
            bids.append((bidding_input_params["curr_time"], bid, bidding_input_params["balance"]))
            return bid
    result = replay("TA-PID", Logged, row, stats.copy())
    windows = {t: d for t, d in stats.groupby("period")}
    totals = np.zeros(2)
    counts = dict(missing=0, below_min=0, zero_both=0, zero_cost_clicks=0, paid=0)
    clipped = 0
    for t, bid, balance in bids:
        if t not in windows:
            counts["missing"] += 1
            continue
        d = windows[t]
        won = d.contact_price_bin.to_numpy() <= (price2bin(bid) if bid > 0 else -1000)
        if not won.any():
            counts["below_min"] += 1
            continue
        c, r = d[[COST, REWARD]].to_numpy()[won].sum(axis=0)
        if c > balance:
            clipped += 1
            r *= balance / c
            c = balance
        totals += [c, r]
        counts["paid" if c >= 1e-8 else "zero_cost_clicks" if r >= 1e-8 else "zero_both"] += 1
    np.testing.assert_allclose(totals, [ref.spend, ref.clicks], atol=1e-7, rtol=1e-8)
    np.testing.assert_allclose(totals, [result["spend"], result["clicks"]], atol=1e-7, rtol=1e-8)
    return dict(campaign_id=int(row.campaign_id), budget_case=case, hours=len(bids),
                clipped=clipped, **counts)


def main():
    os.environ["TZ"] = "UTC"
    time.tzset()
    rev = subprocess.check_output(["git","-C",str(BAT),"rev-parse","HEAD"], text=True).strip()
    if rev != (ROOT / "configs/bat_revision.txt").read_text().strip():
        raise ValueError("Unexpected BAT revision")
    rows, groups = base.load()
    train = rows.loc[rows.split == "train", KEY]
    validation = rows[rows.split == "validation"]
    model = fit(pd.concat([groups.get_group(cid) for cid in train], ignore_index=True))
    print("Train curves", model[-1], flush=True)
    ref = pd.read_csv(ROOT / "results/baselines/runs.csv")
    ref = ref[(ref.method=="TA-PID") & (ref.split=="validation")].set_index([KEY,"budget_case"],verify_integrity=True)
    runs, checks = [], []
    for i, (_, row) in enumerate(validation.iterrows(), 1):
        stats = groups.get_group(row.campaign_id).reset_index(drop=True)
        for case, ratio in base.BUDGETS.items():
            current = row.copy()
            current["auction_budget"] *= ratio
            stored = ref.loc[(row.campaign_id, case), :]
            checks.append(audit(current, stats, case, stored))
            for method in ("Dual", "TA-PID"):
                for factor in GRID:
                    result = run(current, stats, factor, model, method)
                    if method == "TA-PID" and factor == 1:
                        np.testing.assert_allclose([result["clicks"],result["spend"]],
                                                   [stored.clicks,stored.spend], atol=1e-8)
                    runs.append(dict(result, budget_case=case))
        if i == 1 or i % 20 == 0:
            print(f"{i}/{len(validation)}", flush=True)
    df = pd.DataFrame(runs)
    keys = ["method","factor","budget_case"]
    if df.duplicated(keys+[KEY]).any() or len(df)!=4000 or not df.groupby(keys).size().eq(200).all():
        raise ValueError("Incomplete grid")
    df["excess"] = (df.spend - df.budget).clip(lower=0)
    summary = df.groupby(keys).agg(clicks=("clicks","mean"), share=("spend_share","mean"),
        excess=("excess","max"), fallback=("fallback","sum"), hours=("hours_run","sum")).reset_index()
    summary["fallback_share"] = summary.fallback / summary.hours
    scores = summary.groupby(["method","factor"]).clicks.mean().unstack().loc[:,list(GRID)]
    best = {k:float(v) for k,v in scores.idxmax(axis=1).items()}
    report = pd.DataFrame(checks)
    OUT.mkdir(exist_ok=True, parents=True)
    for name, table in [("validation_runs",df),("summary",summary),("audit",report)]:
        table.to_csv(OUT / (name+".csv"), index=False)
    config = dict(revision=rev, grid=GRID, initial_lambda=1., selected=best, train=model[-1])
    (OUT/"selection.json").write_text(json.dumps(config,indent=2,allow_nan=False)+"\n")
    print(report.groupby("budget_case").sum(numeric_only=True).drop(columns=KEY).to_string())
    print(summary.round(6).to_string(index=False))
    print(scores.round(6).to_string())
    print("Selected", best, "OK: 4000 validation runs, 400 audits")


if __name__ == "__main__":
    main()
