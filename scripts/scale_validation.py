"""Exploratory 2x2 sensitivity check. No test replay or parameter selection."""
import os
import time
import subprocess
import numpy as np
import pandas as pd
import tune_bat as t

OUT = t.ROOT/"results/scale_validation"
CASES = ("original","update_only","score_only","both")


def simulate(row, stats, model, case):
    prices, cost, reward, traffic, scale, rare, meta = model
    budget = float(row.auction_budget)
    new_cost = cost * (scale/budget) if case in ("score_only","both") else cost
    update = budget if case in ("update_only","both") else scale
    adjusted = (prices,new_cost,reward,traffic,update,rare,meta)
    result = t.run(row, stats, 2., adjusted, "Dual")
    result.update(variant=case, first_stop=int(result["hours_run"]==1),
                  early=int(result["hours_run"]<row.hours_total))
    return result


def main():
    os.environ["TZ"]="UTC"
    time.tzset()
    rev = subprocess.check_output(["git","-C",str(t.BAT),"rev-parse","HEAD"],text=True).strip()
    if rev != (t.ROOT/"configs/bat_revision.txt").read_text().strip():
        raise ValueError("Unexpected BAT revision")
    rows,groups = t.base.load()
    train = rows.loc[rows.split=="train",t.KEY]
    model = t.fit(pd.concat([groups.get_group(i) for i in train],ignore_index=True))
    saved = pd.read_csv(t.ROOT/"results/tuning/validation_runs.csv")
    saved = saved[(saved.method=="Dual") & (saved.factor==2)].set_index([t.KEY,"budget_case"],verify_integrity=True)
    records = []
    val = rows[rows.split=="validation"]
    for i,(_,row) in enumerate(val.iterrows(),1):
        stats = groups.get_group(row.campaign_id).reset_index(drop=True)
        for b,ratio in t.base.BUDGETS.items():
            current = row.copy()
            current["auction_budget"] = float(row.auction_budget)*ratio
            ref = saved.loc[(row.campaign_id,b),:]
            for case in CASES:
                r = simulate(current,stats,model,case)
                if case=="original":
                    np.testing.assert_allclose([r["clicks"],r["spend"],r["hours_run"]],
                                               [ref.clicks,ref.spend,ref.hours_run],rtol=1e-8,atol=1e-8)
                records.append(dict(r,budget_case=b))
        if i%20==0:
            print(f"{i}/{len(val)}",flush=True)
    df = pd.DataFrame(records)
    keys = [t.KEY,"budget_case"]
    if len(df)!=1600 or df.duplicated(keys+["variant"]).any():
        raise ValueError("Incomplete grid")
    ref = df[df.variant=="original"].set_index(keys).clicks.rename("base_clicks")
    df = df.join(ref,on=keys)
    df["gain"] = df.clicks-df.base_clicks
    summary = df.groupby(["variant","budget_case"]).agg(
        n=("gain","size"), clicks=("clicks","mean"), gain=("gain","mean"),
        median_gain=("gain","median"), share=("spend_share","mean"),
        hours=("hours_run","mean"), first_stop=("first_stop","mean"), early=("early","mean")).reset_index()
    OUT.mkdir(parents=True,exist_ok=True)
    df.to_csv(OUT/"runs.csv",index=False)
    summary.to_csv(OUT/"summary.csv",index=False)
    print(summary.round(6).to_string(index=False))
    print("OK: 1600 validation runs, 400 original results reproduced")


if __name__=="__main__":
    main()
