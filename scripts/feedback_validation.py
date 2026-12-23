"""Exploratory paired diagnostics on validation only. Keep the primary test frozen."""
import os
import subprocess
import time
import numpy as np
import pandas as pd
import tune_bat as t

OUT = t.ROOT / "results/feedback_validation"
KEY = t.KEY
INDEX = [KEY, "budget_case"]
CASES = {"both": (False, 2.), "fixed": (False, 0.),
         "init": (True, 2.), "init_fixed": (True, 0.)}


def initial_price(row, reward, cost):
    # Both matrices are normalized. One day's feasible predicted cost is 1.
    hours = np.arange(int(row.start_hour), int(row.end_hour), 3600) // 3600 % 24
    weight = np.bincount(hours, minlength=24)
    def predicted(lam):
        actions = np.argmax(reward - lam*cost, axis=1)
        return float(weight @ cost[np.arange(24), actions])
    if predicted(0.) <= 1:
        return 0.
    lo, hi = 0., 1.
    for _ in range(60):
        if predicted(hi) <= 1:
            break
        lo, hi = hi, 2*hi
    else:
        raise ValueError("No feasible lambda")
    for _ in range(45):
        mid = (lo+hi)/2
        if predicted(mid) <= 1:
            hi = mid
        else:
            lo = mid
    return hi


def evaluate(row, stats, model, case):
    prices, cost, reward, traffic, scale, rare, meta = model
    budget = float(row.auction_budget)
    scaled = cost * (scale/budget)
    adjusted = (prices, scaled, reward, traffic, budget, rare, meta)
    start = initial_price(row, reward, scaled)
    results = []
    for name, (adaptive, factor) in CASES.items():
        bidder = t.Dual(adjusted, factor)
        lam = start if adaptive else 1.
        bidder.lam = lam
        np.random.seed(42)
        r = t.replay(name, lambda params: bidder, row, stats.copy())
        if (not np.isfinite([r["clicks"], r["spend"], lam]).all()
                or not -1e-8 <= r["spend"] <= budget+1e-8):
            raise ValueError(r)
        r.update(campaign_id=int(row.campaign_id), budget_case=case, lambda0=lam,
                 early=int(r["hours_run"] < row.hours_total))
        results.append(r)
    return results


def paired(df, scale, ref, alm):
    keys = INDEX + ["method"]
    scores = df.pivot(index=INDEX, columns="method", values="clicks")
    baseline = scale.pivot(index=INDEX, columns="variant", values="clicks")
    if len(df)!=1600 or df.duplicated(keys).any() or scores.shape!=(400,4) or baseline.shape!=(400,4):
        raise ValueError("Incomplete paired grid")
    cols = ["clicks","spend","hours_run"]
    current = df[df.method=="both"].set_index(INDEX).sort_index()
    saved = scale[scale.variant=="both"].set_index(INDEX).sort_index()
    pd.testing.assert_index_equal(current.index,saved.index)
    np.testing.assert_allclose(current[cols],saved[cols],rtol=1e-8,atol=1e-8)
    scores = scores.join(baseline.drop(columns="both"),how="outer")
    for label, frame in [("PID", ref), ("ALM", alm)]:
        scores = scores.join(frame.set_index(INDEX, verify_integrity=True).clicks.rename(label),how="outer")
    if len(scores)!=400 or not np.isfinite(scores.to_numpy()).all():
        raise ValueError("Different validation sets")
    rng = np.random.default_rng(42)
    idx = rng.integers(0,200,size=(10000,200))
    rows = []
    for left,right in [("both","original"),("score_only","original"),("update_only","original"),
                       ("both","score_only"),("both","fixed"),("init","init_fixed"),
                       ("init","both"),("both","PID"),("both","ALM"),("init","PID"),("init","ALM")]:
        d = (scores[left]-scores[right]).unstack("budget_case")
        if d.shape!=(200,2) or d.isna().any().any():
            raise ValueError("Incomplete budgets")
        for b,x in [("B",d["B"]),("B/2",d["B/2"]),("change",d["B/2"]-d["B"])]:
            low,high = np.quantile(x.to_numpy()[idx].mean(axis=1),[.025,.975])
            rows.append(dict(left=left,right=right,contrast=b,mean=x.mean(),median=x.median(),
                             low=low,high=high,win=(x>1e-8).mean(),tie=(x.abs()<=1e-8).mean()))
    return pd.DataFrame(rows)


def main():
    os.environ["TZ"]="UTC"
    time.tzset()
    rev = subprocess.check_output(["git","-C",str(t.BAT),"rev-parse","HEAD"],text=True).strip()
    if rev != (t.ROOT/"configs/bat_revision.txt").read_text().strip():
        raise ValueError("Check BAT revision")
    folder = t.ROOT/"results"
    scale = pd.read_csv(folder/"scale_validation/runs.csv")
    ref = pd.read_csv(folder/"tuning/validation_runs.csv")
    ref = ref[(ref.method=="TA-PID") & (ref.factor==.25)]
    alm = pd.read_csv(folder/"baselines/runs.csv")
    alm = alm[(alm.split=="validation") & (alm.method=="ALM")]
    rows,groups = t.base.load()
    train = rows.loc[rows.split=="train",KEY]
    model = t.fit(pd.concat([groups.get_group(i) for i in train],ignore_index=True))
    records = []
    for i,(_,row) in enumerate(rows[rows.split=="validation"].iterrows(),1):
        stats = groups.get_group(row.campaign_id).reset_index(drop=True)
        for case,ratio in t.base.BUDGETS.items():
            current = row.copy()
            current["auction_budget"] = float(row.auction_budget)*ratio
            records.extend(evaluate(current,stats,model,case))
        if i%25==0:
            print(f"{i}/200",flush=True)
    df = pd.DataFrame(records)
    effects = paired(df,scale,ref,alm)
    summary = df.groupby(["method","budget_case"]).agg(
        n=(KEY,"size"), clicks=("clicks","mean"), median=("clicks","median"),
        share=("spend_share","mean"), early=("early","mean"), hours=("hours_run","mean"),
        median_lambda=("lambda0","median")).reset_index()
    OUT.mkdir(exist_ok=True,parents=True)
    for name,frame in [("runs",df),("effects",effects),("summary",summary)]:
        frame.to_csv(OUT/(name+".csv"),index=False)
    print(summary.round(6).to_string(index=False))
    print(effects.round(6).to_string(index=False))
    print("OK: 1600 validation runs, 400 normalized results reproduced")


if __name__=="__main__":
    main()
