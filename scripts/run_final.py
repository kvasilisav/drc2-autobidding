"""Frozen test evaluation for BAT VCG. Run from repository root."""
import json
import os
import subprocess
import time

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

import tune_bat as t
import run_bat_smoke as bat
from run_bat_baselines import COLUMNS, BUDGETS

ROOT = bat.ROOT
OUT = ROOT / "results/final"
KEY = "campaign_id"
LABELS = ["Dual", "TA-PID", "ALM", "Dual ×1", "TA-PID ×1"]
GRID = np.arange(101)


def inputs():
    config = json.loads((ROOT / "results/tuning/selection.json").read_text())
    rev = subprocess.check_output(["git","-C",str(bat.BAT),"rev-parse","HEAD"],text=True).strip()
    if rev != config["revision"] or rev != (ROOT/"configs/bat_revision.txt").read_text().strip():
        raise ValueError("Check BAT revision")
    if config["selected"] != {"Dual":2., "TA-PID":.25} or config["initial_lambda"] != 1:
        raise ValueError("Unexpected validation selection")
    split = pd.read_csv(ROOT/"configs/splits.csv")
    train = split.loc[split.split=="train",KEY]
    test = split[split.split=="test"]
    if len(train)!=600 or len(test)!=200 or not split[KEY].is_unique or not split.item_id.is_unique:
        raise ValueError("Invalid split")
    if split.loc[split.split!="test","end_hour"].max() > test.start_hour.min():
        raise ValueError("Time overlap")
    meta = pd.read_csv(bat.DATA/"campaigns.csv")
    rows = test.merge(meta[meta[KEY].isin(test[KEY])], validate="one_to_one",
                      on=[KEY,"item_id","campaign_start","campaign_end","auction_budget"])
    if len(rows)!=200 or not (rows.auction_budget>0).all():
        raise ValueError("Test metadata mismatch")
    stats = pd.read_csv(bat.DATA/"selected_hours.csv.gz",usecols=COLUMNS)
    groups = stats.groupby(KEY,sort=False)
    model = t.fit(pd.concat([groups.get_group(i) for i in train],ignore_index=True))
    for k,v in config["train"].items():
        np.testing.assert_allclose(model[-1][k],v,rtol=1e-10,atol=1e-12)
    return rows,groups,model,config["selected"]


def trial(row, stats, model, method, factor):
    balances = []
    def factory(params):
        if method.startswith("Dual"):
            obj = t.Dual(model, factor)
        elif method=="ALM":
            obj = bat.LinearBidder(params)
        else:
            gains = {k:v*factor for k,v in bat.TAPIDBidder.default_params["k_dict"].items()}
            obj = bat.TAPIDBidder(dict(params,k_dict=gains))
        original = obj.place_bid
        def recorded(bidding_input_params, history):
            balances.append(float(bidding_input_params["balance"]))
            return original(bidding_input_params=bidding_input_params, history=history)
        obj.place_bid = recorded
        return obj
    np.random.seed(42)
    r = bat.replay(method,factory,row,stats.copy())
    r.update(campaign_id=int(row.campaign_id),factor=factor)
    budget = r["budget"]
    if (len(balances)!=r["hours_run"] or len(balances)>row.hours_total
            or not np.isfinite([r["clicks"],r["spend"],budget]).all()
            or not -1e-8 <= r["spend"] <= budget+1e-8 or r["clicks"] < -1e-8):
        raise ValueError(r)
    r["excess"] = max(0.,r["spend"]-budget)
    r["ended_early"] = int(len(balances)<row.hours_total)
    ends = np.minimum(row.start_hour + 3600*np.arange(1,len(balances)+1),row.campaign_end)
    pct = 100*(ends-row.campaign_start)/(row.campaign_end-row.campaign_start)
    cumulative = np.r_[1-np.asarray(balances)/budget, r["spend_share"]]
    return r, cumulative[np.searchsorted(pct, GRID, side="right")]


def analyze(df):
    if len(df)!=2000 or df.duplicated([KEY,"method","budget_case"]).any():
        raise ValueError("Incomplete test runs")
    wide = df.pivot(index=KEY,columns=["method","budget_case"],values="clicks")
    if wide.shape!=(200,10) or wide.isna().any().any():
        raise ValueError("Incomplete pairs")
    idx = np.random.default_rng(42).integers(0,len(wide),size=(10000,len(wide)))
    effects, paired = [], pd.DataFrame(index=wide.index)
    for left,right in [("Dual","TA-PID"),("Dual","TA-PID ×1"),("Dual ×1","TA-PID ×1"),
                       ("Dual","Dual ×1"),("Dual","ALM")]:
        d = {case:wide[left,case]-wide[right,case] for case in BUDGETS}
        d["change"] = d["B/2"]-d["B"]
        for case,s in d.items():
            paired[f"{left} vs {right} {case}"] = s
            lo,hi = np.quantile(s.to_numpy()[idx].mean(axis=1),[.025,.975])
            effects.append(dict(left=left,right=right,contrast=case,mean=s.mean(),
                                low=lo,high=hi,median=s.median(),positive=(s>1e-8).mean()))
    summary = df.groupby(["method","budget_case"]).agg(n=(KEY,"size"),clicks=("clicks","mean"),
        spend_share=("spend_share","mean"),max_excess=("excess","max"),
        hours=("hours_run","mean"),early_share=("ended_early","mean")).reset_index()
    return summary,paired.reset_index(),pd.DataFrame(effects)


def plots(paired, paths):
    colors = ["#00786b","#bf482b","#435174","#72b7ae","#dc956f"]
    fig,axes = plt.subplots(1,2,figsize=(10,4),layout="constrained",sharey=True)
    for ax,case in zip(axes,BUDGETS):
        for j,label in enumerate(LABELS):
            ax.step(GRID,100*paths[label,case],where="post",label=label,
                    color=colors[j],linestyle="-" if j<3 else "--")
        ax.set(title=case,xlabel="Прошло времени, %",xlim=(0,100),ylim=(0,103))
        ax.grid(alpha=.2)
    axes[0].set_ylabel("Средняя доля израсходованного бюджета, %")
    axes[1].legend(fontsize=8)
    fig.savefig(OUT/"pacing.png",dpi=170)
    plt.close(fig)
    fig,axes = plt.subplots(1,3,figsize=(11,4),layout="constrained")
    for ax,col,title in zip(axes,paired.columns[1:4],["B","B/2","Изменение разности"]):
        v = np.sort(paired[col].to_numpy())
        ax.axhline(0,color="0.5",lw=1)
        ax.scatter(np.arange(1,len(v)+1),v,s=9,color=colors[0])
        ax.axhline(v.mean(),color=colors[1],ls="--",label="Среднее")
        ax.set(title=title,xlabel="Ранг кампании")
    axes[0].set_ylabel("Разность ожидаемых кликов")
    axes[2].legend()
    fig.suptitle("Dual − TA-PID на test · сортировка внутри каждой панели")
    fig.savefig(OUT/"paired.png",dpi=170)
    plt.close(fig)


def main():
    os.environ["TZ"]="UTC"
    time.tzset()
    rows,groups,model,selected = inputs()
    paths = {(m,c):np.zeros(len(GRID)) for m in LABELS for c in BUDGETS}
    runs = []
    for i,(_,row) in enumerate(rows.iterrows(),1):
        stats = groups.get_group(row.campaign_id).reset_index(drop=True)
        if (stats.period.min()!=row.start_hour or stats.period.max()>=row.end_hour
                or stats.period.nunique()!=row.hours_logged or not np.isfinite(stats.to_numpy()).all()):
            raise ValueError(row.campaign_id)
        for case,ratio in BUDGETS.items():
            current = row.copy()
            current["auction_budget"] = float(row.auction_budget)*ratio
            for method in LABELS:
                r,curve = trial(current,stats,model,method,selected.get(method,1.))
                paths[method,case] += curve/len(rows)
                runs.append(dict(r,budget_case=case))
        if i==1 or i%20==0:
            print(f"{i}/{len(rows)}",flush=True)
    df = pd.DataFrame(runs)
    summary,paired,effects = analyze(df)
    pacing = pd.DataFrame({"elapsed_pct":GRID,**{f"{m} {c}":v for (m,c),v in paths.items()}})
    OUT.mkdir(parents=True,exist_ok=True)
    plots(paired,paths)
    for name,data in zip(["runs","summary","paired","effects","pacing"],[df,summary,paired,effects,pacing]):
        data.to_csv(OUT/(name+".csv"),index=False)
    print(summary.round(6).to_string(index=False))
    print(effects.round(6).to_string(index=False))
    print("OK: 2000 test runs, 200 paired campaigns, 10000 bootstrap samples")


if __name__=="__main__":
    main()
