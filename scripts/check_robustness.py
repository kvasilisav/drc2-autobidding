"""Descriptive checks on frozen predictions. No refitting or filtering of test."""
import numpy as np
import pandas as pd
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results/final"
KEY = "campaign_id"


def checks(df, splits):
    wide = df.pivot(index=KEY, columns=["method", "budget_case"], values="clicks")
    test = splits.loc[splits.split == "test"].set_index(KEY)
    if len(test)!=200 or not test.index.is_unique or set(test.index)!=set(wide.index) or wide.isna().any().any():
        raise ValueError("Check test pairs")
    d = {b:wide["Dual", b] - wide["TA-PID", b] for b in ["B", "B/2"]}
    d["change"] = d["B/2"] - d["B"]
    rng = np.random.default_rng(42)
    rows = []
    for label, series in d.items():
        x = series.to_numpy()
        n = len(x)
        loo = (x.sum()-x)/(n-1)
        idx = rng.integers(0,n,(10000,n))
        low, high = np.quantile(np.median(x[idx],axis=1),[.025,.975])
        row = dict(contrast=label, mean=x.mean(), median=np.median(x),
                   median_low=low, median_high=high, loo_min=loo.min(), loo_max=loo.max())
        for pct in [1,5,10]:
            k = n*pct//100
            row[f"trim_{pct}"] = np.sort(x)[k:-k].mean()
        rows.append(row)
    data = pd.DataFrame(d).join(test[["auction_budget"]])
    data["group"] = pd.qcut(data.auction_budget,4,duplicates="drop")
    groups = data.groupby("group", observed=True).agg(
        n=("change","size"), min_budget=("auction_budget","min"),
        max_budget=("auction_budget","max"), mean_change=("change","mean"),
        median_change=("change","median")).reset_index()
    distribution = []
    for (m,b),g in df.groupby(["method","budget_case"]):
        clicks = g.clicks
        shares = {f"top{k}": clicks.nlargest(k).sum()/clicks.sum() if clicks.sum()>0 else np.nan
                  for k in (1,5,10)}
        distribution.append(dict(method=m,case=b,median=clicks.median(),
            zero_cost_clicks=((g.spend<1e-8)&(clicks>1e-8)).mean(),**shares))
    return pd.DataFrame(rows),groups,pd.DataFrame(distribution)


if __name__=="__main__":
    tables = checks(pd.read_csv(OUT/"runs.csv"),pd.read_csv(ROOT/"configs/splits.csv"))
    np.testing.assert_allclose(tables[0]["mean"],[-16.827648,-17.851775,-1.024126],atol=1e-6)
    for name,frame in zip(["robustness","budget_groups","concentration"],tables):
        frame.to_csv(OUT/(name+".csv"),index=False)
        print(frame.round(5).to_string(index=False))
