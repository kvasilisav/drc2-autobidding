"""Descriptive audit of the selected TA-PID on test. No files are modified."""
import os
import time

import numpy as np
import pandas as pd

import run_final as final

EPS = 1e-8


def increments(history, budget):
    # BAT reports unadjusted step values in spend_history and clicks_history.
    cost = -np.diff(np.r_[budget, history.balance.to_numpy()])
    clicks = np.diff(np.r_[0., history.clicks.to_numpy()])
    return np.column_stack((cost, clicks))


def describe(label, pairs):
    cost, clicks = np.asarray(pairs).T
    mask = (cost < EPS) & (clicks > EPS)
    share = clicks[mask].sum() / clicks.sum() if clicks.sum() else np.nan
    print(f"{label}: {mask.sum()}/{len(mask)}, {share:.2%} of expected clicks")


def main():
    os.environ["TZ"] = "UTC"
    time.tzset()
    rows, groups, _, selected = final.inputs()
    runs = pd.read_csv(final.OUT / "runs.csv")
    ref = runs.loc[runs.method == "TA-PID"].set_index(
        ["campaign_id", "budget_case"], verify_integrity=True
    )
    bidder = final.bat.TAPIDBidder
    gains = {k: v * selected["TA-PID"] for k, v in bidder.default_params["k_dict"].items()}

    def factory(params):
        return bidder(dict(params, k_dict=gains.copy()))

    for case, ratio in final.BUDGETS.items():
        windows, campaigns = [], []
        for _, row in rows.iterrows():
            cid = int(row.campaign_id)
            current = row.copy()
            current["auction_budget"] = float(row.auction_budget) * ratio
            stats = groups.get_group(cid).reset_index(drop=True)
            history = []
            np.random.seed(42)
            final.bat.replay("TA-PID", factory, current, stats, on_history=history.append)
            values = increments(history[0], current.auction_budget)
            saved = ref.loc[(cid, case), ["spend", "clicks", "hours_run"]].to_numpy(float)
            np.testing.assert_allclose(np.r_[values.sum(axis=0), len(values)], saved,
                                       atol=EPS, rtol=0, err_msg=f"{cid} {case}")
            campaigns.append(saved[:2])
            windows.append(values)
        describe(f"{case} campaigns", campaigns)
        describe(f"{case} windows", np.vstack(windows))


if __name__ == "__main__":
    main()
