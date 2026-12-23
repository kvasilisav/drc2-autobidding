"""Replay stock BAT bidders on train and validation in UTC.

Run from the repository root with python scripts/run_bat_baselines.py.
The paired contrast is TA-PID minus ALM, in expected clicks per campaign.
"""
import os
import subprocess
import time

import numpy as np
import pandas as pd

import run_bat_smoke as bat

KEY = "campaign_id"
OUT = bat.ROOT / "results/baselines"
SIZES = {"train": 600, "validation": 200}
METHODS = {"ALM": bat.LinearBidder, "TA-PID": bat.TAPIDBidder}
BUDGETS = {"B": 1.0, "B/2": 0.5}
COLUMNS = [KEY, "period", "contact_price_bin", "AuctionWinBidSurplus",
           "AuctionClicksSurplus", "AuctionVisibilitySurplus", "AuctionContactsSurplus"]


def load():
    split = pd.read_csv(bat.ROOT / "configs/splits.csv")
    selected = split[split.split.isin(SIZES)].copy()
    if (selected.split.value_counts().to_dict() != SIZES or not split[KEY].is_unique
            or not split.item_id.is_unique or bat.CAMPAIGN_ID in set(selected[KEY])):
        raise ValueError("Check configs/splits.csv")
    meta = pd.read_csv(bat.DATA / "campaigns.csv")
    meta = meta[meta[KEY].isin(selected[KEY])]
    keys = [KEY, "item_id", "campaign_start", "campaign_end", "auction_budget"]
    rows = selected.merge(meta, on=keys, validate="one_to_one")
    if len(rows) != len(selected) or not (rows.auction_budget > 0).all():
        raise ValueError("Metadata and splits disagree")
    stats = pd.read_csv(bat.DATA / "selected_hours.csv.gz", usecols=COLUMNS)
    stats = stats[stats[KEY].isin(selected[KEY])]
    if not np.isfinite(stats.to_numpy()).all():
        raise ValueError("Invalid cached statistics")
    return rows, stats.groupby(KEY, sort=False)


def evaluate(row, stats):
    cid = int(row.campaign_id)
    if (stats.period.nunique() != row.hours_logged or stats.period.min() != row.start_hour
            or stats.period.max() >= row.end_hour):
        raise ValueError(f"{cid}: check cached hours")
    results = []
    for case, factor in BUDGETS.items():
        fields = row.copy()
        fields["auction_budget"] = float(row.auction_budget) * factor
        for method, bidder in METHODS.items():
            np.random.seed(42)
            try:
                result = bat.replay(method, bidder, fields, stats.copy())
            except Exception as exc:
                raise RuntimeError(f"campaign={cid}, budget={case}, method={method}") from exc
            # The smoke script labels its output with a constant control ID.
            result.update(campaign_id=cid, split=row.split, budget_case=case)
            if (not np.isfinite([result["spend"], result["clicks"], result["budget"]]).all()
                    or abs(result["budget"] - fields["auction_budget"]) > 1e-8
                    or not -1e-8 <= result["spend"] <= result["budget"] + 1e-8
                    or result["clicks"] < -1e-8 or result["hours_run"] > row.hours_total):
                raise ValueError(f"Invalid result: {result}")
            results.append(result)
    return results


def summarize(runs, rows):
    index = ["split", KEY, "budget_case"]
    pair = runs.pivot(index=index, columns="method", values="clicks")
    if (len(pair) != 2 * len(rows) or pair.isna().any().any()
            or len(runs) != 4 * len(rows) or set(runs[KEY]) != set(rows[KEY])):
        raise ValueError("Incomplete paired runs")
    pair["delta_clicks"] = pair["TA-PID"] - pair["ALM"]
    summary = runs.groupby(["split", "budget_case", "method"]).agg(
        campaigns=(KEY, "size"), mean_clicks=("clicks", "mean"),
        median_clicks=("clicks", "median"), mean_spend=("spend", "mean"),
        mean_spend_share=("spend_share", "mean")).reset_index()
    return summary, pair.reset_index()


def main():
    os.environ["TZ"] = "UTC"
    time.tzset()
    revision = (bat.ROOT / "configs/bat_revision.txt").read_text().strip()
    actual = subprocess.check_output(["git", "-C", str(bat.BAT), "rev-parse", "HEAD"],
                                     text=True).strip()
    if revision != actual:
        raise SystemExit(f"BAT revision {actual}, expected {revision}")
    rows, groups = load()
    results = []
    started = time.monotonic()
    for i, (_, row) in enumerate(rows.iterrows(), 1):
        stats = groups.get_group(row.campaign_id).reset_index(drop=True)
        results.extend(evaluate(row, stats))
        if i == 1 or i % 25 == 0:
            print(f"{i}/{len(rows)} campaigns, {time.monotonic()-started:.1f}s", flush=True)
    runs = pd.DataFrame(results)
    summary, pairs = summarize(runs, rows)
    OUT.mkdir(parents=True, exist_ok=True)
    for name, frame in [("runs", runs), ("summary", summary), ("pairs", pairs)]:
        temp = OUT / f"{name}.tmp"
        frame.to_csv(temp, index=False)
        temp.replace(OUT / f"{name}.csv")
    print(summary.round(5).to_string(index=False))
    print("Mean paired clicks (TA-PID minus ALM)")
    print(pairs.groupby(["split", "budget_case"]).delta_clicks.mean().round(5))
    print(f"OK: {len(runs)} runs, {len(pairs)} pairs, budget checks passed")


if __name__ == "__main__":
    main()
