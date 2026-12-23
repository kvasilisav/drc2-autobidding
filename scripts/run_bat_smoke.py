"""Run BAT's two reference bidders on one fixed VCG campaign."""
import os
from pathlib import Path
import random
import sys
import time

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
BAT = ROOT / "vendor/BAT"
DATA = ROOT / "data/raw/vcg"
RESULT = ROOT / "results/bat_smoke.csv"
CAMPAIGN_ID = 38906860
FILE_SIZES = {"campaigns.csv": 21484826, "stats.csv": 2511182053}

sys.path.insert(0, str(BAT))
from simulator.model.linear_bidder import LinearBidder
from simulator.model.ta_pid import TAPIDBidder
from simulator.simulation.modules import Campaign
from simulator.simulation.simulate import simulate_campaign


def load_campaign():
    for name, size in FILE_SIZES.items():
        path = DATA / name
        if not path.is_file() or path.stat().st_size != size:
            raise SystemExit(f"Проверь загрузку {path}: ожидается {size} байт.")
    campaigns = pd.read_csv(DATA / "campaigns.csv")
    matches = campaigns.loc[campaigns.campaign_id == CAMPAIGN_ID]
    if len(matches) != 1:
        raise ValueError(f"Expected one campaign record, found {len(matches)}")
    row = matches.iloc[0]
    columns = ["campaign_id", "period", "contact_price_bin", "AuctionWinBidSurplus",
               "AuctionClicksSurplus", "AuctionVisibilitySurplus", "AuctionContactsSurplus"]
    parts = []
    print("Читаю stats.csv порциями и выбираю строки кампании.", flush=True)
    for chunk in pd.read_csv(DATA / "stats.csv", usecols=columns, chunksize=200_000):
        subset = chunk.loc[chunk.campaign_id == CAMPAIGN_ID]
        if len(subset):
            parts.append(subset.copy())
    if not parts:
        raise ValueError("No statistics for the selected campaign")
    stats = pd.concat(parts, ignore_index=True)
    first_hour = int(row.campaign_start) // 3600 * 3600
    last_hour = (int(row.campaign_end) - 1) // 3600 * 3600
    stats = stats.loc[stats.period.between(first_hour, last_hour)].copy()
    if not stats.period.eq(first_hour).any():
        raise ValueError("Missing opening hour in BAT statistics")
    if not np.isfinite(stats.to_numpy()).all():
        raise ValueError("Non-finite value in the selected campaign")
    return row, stats


def replay(label, bidder_class, row, stats, *, on_history=None):
    budget = float(row.auction_budget)
    keys = ["item_id", "campaign_id", "loc_id", "region_id", "microcat_ext",
            "campaign_start", "campaign_end"]
    fields = {key: int(row[key]) for key in keys}
    start = fields["campaign_start"]
    campaign = Campaign(**fields, logical_category=row.logical_category, initial_balance=budget,
                        balance=budget, prev_balance=budget, curr_time=start, prev_time=start)
    random.seed(42)
    bidder = bidder_class({"traffic_path": str(BAT / "data/traffic_share.csv")})
    history = simulate_campaign(campaign, bidder, stats, auction_mode="VCG").to_data_frame()
    if history.empty:
        raise ValueError(f"{label}: empty BAT history")
    balances = history.balance.to_numpy()
    clicks = history.clicks.to_numpy()
    tol = 1e-8
    if (not np.isfinite(history[["bid", "balance", "clicks"]]).all().all()
            or np.any(balances < -tol) or np.any(np.diff(np.r_[budget, balances]) > tol)
            or np.any(np.diff(np.r_[0, clicks]) < -tol)):
        raise ValueError(f"{label}: invalid BAT trajectory")
    hours = (int(row.campaign_end) - (start // 3600 * 3600) + 3599) // 3600
    if len(history) != hours and campaign.balance >= 1e-5:
        raise ValueError(f"{label}: replay stopped before budget or horizon was reached")
    spent = budget - float(campaign.balance)
    if on_history is not None:
        on_history(history)
    return dict(method=label, campaign_id=fields["campaign_id"], budget=budget,
                spend=spent, spend_share=spent / budget, clicks=float(campaign.clicks),
                hours_run=len(history), hours_logged=stats.period.nunique(), hours_total=hours)


def main():
    os.environ["TZ"] = "UTC"
    time.tzset()
    row, stats = load_campaign()
    results = pd.DataFrame([replay(name, cls, row, stats)
                            for name, cls in [("ALM", LinearBidder), ("TA-PID", TAPIDBidder)]])
    RESULT.parent.mkdir(exist_ok=True)
    temp = RESULT.with_suffix(".tmp")
    results.to_csv(temp, index=False)
    temp.replace(RESULT)
    print(results.to_string(index=False))
    print("OK:", RESULT.relative_to(ROOT))


if __name__ == "__main__":
    main()
