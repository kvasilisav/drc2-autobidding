"""Chronological BAT VCG split and train-only diagnostics. Run from the project root."""
from pathlib import Path
import hashlib
import sys

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data/raw/vcg"
OUT = ROOT / "results/eda"
SPLIT = ROOT / "configs/splits.csv"
CACHE = RAW / "selected_hours.csv.gz"
SIZES = {"train": 600, "validation": 200, "test": 200}
HOUR = 3600
SMOKE = 38906860
KEY = "campaign_id"


SOURCE_HASHES = {
    "campaigns.csv": "b13d432bbd9144e71115bb8c420b780379668e15c87a3f41d2b1333b069ed93a",
    "stats.csv": "28f6b21a42f00551060e9f1a1459c08de483ba254262469c4c8cf03a01c18245",
}


def check_inputs():
    print("Проверяю SHA-256 исходных CSV", flush=True)
    for name, expected in SOURCE_HASHES.items():
        path = RAW / name
        if not path.is_file():
            raise SystemExit(f"Отсутствует {path}")
        digest = hashlib.sha256()
        with path.open("rb") as source:
            for block in iter(lambda: source.read(8 * 1024 * 1024), b""):
                digest.update(block)
        if digest.hexdigest() != expected:
            raise SystemExit(f"SHA-256 не совпадает для {name}. "
                             f"Файл отличается от BAT cd15e02. Проверь загрузку. "
                             f"Получено {digest.hexdigest()}")
    print("SHA-256 OK", flush=True)


def read_stats(columns=None):
    # BAT stores integer UTC timestamps as decimal values such as 518569200.0.
    with pd.read_csv(RAW / "stats.csv", usecols=columns, chunksize=200000,
                     dtype={KEY: "int64", "period": "float64"}, low_memory=False) as reader:
        for chunk in reader:
            period = chunk["period"]
            if not np.isfinite(period).all() or (period % HOUR != 0).any():
                raise ValueError("Invalid BAT period in input")
            chunk["period"] = period.astype("int64")
            yield chunk


def choose_campaigns():
    data = pd.read_csv(RAW / "campaigns.csv")
    counts = [("raw_rows", len(data))]

    def keep(label, mask):
        nonlocal data
        data = data.loc[mask].copy()
        counts.append((label, len(data)))

    keep("unique_id", ~data[KEY].duplicated(keep=False))
    keep("exclude_smoke", data[KEY] != SMOKE)
    keep("positive_budget_24h", (data.auction_budget > 0) &
         (data.campaign_end - data.campaign_start == 86400))
    data["start_hour"] = data.campaign_start // HOUR * HOUR
    data["end_hour"] = (data.campaign_end + HOUR - 1) // HOUR * HOUR
    data["hours_total"] = (data.end_hour - data.start_hour) // HOUR
    print("1/2  Считаю покрытие по ID и времени", flush=True)
    windows = []
    for chunk in read_stats([KEY, "period"]):
        windows.append(chunk.drop_duplicates())
    times = pd.concat(windows, ignore_index=True).drop_duplicates()
    if (times.period % HOUR != 0).any():
        raise ValueError("Unexpected BAT period alignment")
    times = times.merge(data[[KEY, "start_hour", "end_hour"]], on=KEY)
    times = times.loc[(times.period >= times.start_hour) & (times.period < times.end_hour)]
    coverage = times.groupby(KEY).period.agg(first_log="min", hours_logged="size")
    data = data.join(coverage, on=KEY)
    keep("opening_hour", data.first_log == data.start_hour)
    data["hours_logged"] = data.hours_logged.astype(int)
    data["coverage"] = data.hours_logged / data.hours_total
    keep("coverage_60pct", data.coverage >= .60)
    data = data.sort_values(["campaign_start", KEY])
    keep("first_per_item", ~data.item_id.duplicated())
    cuts = data.start_hour.quantile([.60, .80], interpolation="lower").astype(int)
    left, right = cuts.tolist()
    data["split"] = np.select(
        [data.end_hour <= left, (data.start_hour >= left) & (data.end_hour <= right),
         data.start_hour >= right], list(SIZES), default="boundary")
    keep("whole_windows", data.split != "boundary")
    # Stable pseudo-random ranking independent of pandas versions and rewards.
    data["rank_key"] = data[KEY].map(lambda cid: hashlib.sha256(f"42:{cid}".encode()).hexdigest())
    parts = []
    for label, n in SIZES.items():
        pool = data.loc[data.split == label]
        print(label, len(pool), "доступно,", n, "отобрано")
        if len(pool) < n:
            raise ValueError(f"Too few eligible campaigns for {label}")
        parts.append(pool.sort_values("rank_key").head(n))
    selected = pd.concat(parts).sort_values(["campaign_start", KEY])
    counts.append(("sample", len(selected)))
    flow = pd.DataFrame(counts, columns=["stage", "remaining"])
    flow["removed"] = -flow.remaining.diff().fillna(0).astype(int)
    flow.to_csv(OUT / "filters.csv", index=False)
    print("Границы UTC:", pd.to_datetime([left, right], unit="s").tolist())
    selected = selected[[KEY, "item_id", "split", "campaign_start", "campaign_end",
                         "start_hour", "end_hour", "hours_logged", "hours_total", "auction_budget"]]
    return selected


def cache_stats(selected):
    print("2/2  Собираю почасовые строки для повторных прогонов", flush=True)
    pieces = []
    ids = selected[KEY]
    for chunk in read_stats():
        pieces.append(chunk.loc[chunk[KEY].isin(ids)].copy())
    stats = pd.concat(pieces, ignore_index=True).merge(
        selected[[KEY, "start_hour", "end_hour"]], on=KEY, validate="many_to_one")
    stats = stats.loc[(stats.period >= stats.start_hour) & (stats.period < stats.end_hour)]
    stats = stats.drop(columns=["start_hour", "end_hour"]).sort_values([KEY, "period", "contact_price_bin"])
    stats.to_csv(CACHE, index=False, compression="gzip")
    return stats


def diagnostics(selected, stats):
    train = selected.loc[selected.split == "train"]
    stats = stats.loc[stats[KEY].isin(train[KEY])]
    # Fixed bid from the training distribution, before any budget truncation.
    price_bin = int(stats.contact_price_bin.median())
    metrics = ["AuctionWinBidSurplus", "AuctionClicksSurplus"]
    idx = [KEY, "period"]
    base = stats[idx].drop_duplicates().set_index(idx)
    summed = stats[stats.contact_price_bin <= price_bin].groupby(idx)[metrics].sum()
    hourly = base.join(summed).fillna(0).reset_index()
    hourly.columns = [KEY, "period", "cost", "clicks"]
    hourly["hour"] = hourly.period.astype(int) // HOUR % 24
    by_hour = hourly.groupby("hour").agg(logged=("cost", "size"), mean_cost=("cost", "mean"),
                                         mean_clicks=("clicks", "mean")).reindex(range(24))
    planned = np.concatenate([np.arange(r.start_hour, r.end_hour, HOUR) for r in train.itertuples()])
    by_hour["scheduled"] = np.bincount(planned // HOUR % 24, minlength=24)
    by_hour["logged"] = by_hour.logged.fillna(0).astype(int)
    by_hour["coverage"] = by_hour.logged / by_hour.scheduled
    by_hour["price_bin"] = price_bin
    by_hour.to_csv(OUT / "train_hourly.csv", float_format="%.9g")
    cost = hourly.groupby(KEY).cost.sum().reindex(train[KEY]).to_numpy()
    print("Train, bin", price_bin, "часовых окон с логами", len(hourly))
    print("Расход выше B и B/2 при фиксированной ставке:",
          int((cost > train.auction_budget).sum()), int((cost > train.auction_budget / 2).sum()))
    fig, axes = plt.subplots(3, 1, figsize=(9, 6.8), sharex=True, layout="constrained")
    fig.suptitle(f"BAT VCG · train · 600 кампаний · фиксированный ценовой бин {price_bin}")
    for ax, col, label, color in zip(axes, ["coverage", "mean_cost", "mean_clicks"],
                                     ["Доля окон с логами", "Средний расход", "Средние клики"],
                                     ["#64748b", "#16796d", "#8c4c28"]):
        ax.plot(by_hour.index, by_hour[col], marker="o", markersize=4, color=color)
        ax.set_ylabel(label)
        ax.grid(axis="y", alpha=.2)
        ax.set_ylim(bottom=0)
        ax.spines[["top", "right"]].set_visible(False)
    axes[0].set_ylim(0, 1.05)
    axes[-1].set_xticks(range(24))
    axes[-1].set_xlabel("Час UTC · расход и клики усреднены по окнам с логами до ограничения бюджета")
    fig.savefig(OUT / "train_hourly.png", dpi=150)
    plt.close(fig)


def verify(selected):
    if (not selected[KEY].is_unique or not selected.item_id.is_unique or SMOKE in set(selected[KEY])
            or not (selected.hours_logged / selected.hours_total >= .60).all()
            or selected.split.value_counts().to_dict() != SIZES):
        raise ValueError("Invalid split membership or coverage")
    end = 0
    for label in SIZES:
        group = selected.loc[selected.split == label]
        if group.start_hour.min() < end:
            raise ValueError("Overlapping time windows")
        end = group.end_hour.max()
    if not CACHE.is_file():
        raise ValueError("Missing selected_hours.csv.gz")
    times = pd.read_csv(CACHE, usecols=[KEY, "period"]).drop_duplicates()
    windows = times.groupby(KEY).period.agg(["min", "max", "size"]).reindex(selected[KEY])
    if (times[KEY].nunique() != len(selected)
            or not np.array_equal(windows["min"], selected.start_hour)
            or not np.array_equal(windows["size"], selected.hours_logged)
            or not (windows["max"].to_numpy() < selected.end_hour.to_numpy()).all()):
        raise ValueError("Cached hours do not match split")
    print("OK: 600 train / 200 validation / 200 test. ID, время и покрытие проверены.")


if __name__ == "__main__":
    if sys.argv[1:] == ["--check"]:
        verify(pd.read_csv(SPLIT))
    elif not sys.argv[1:]:
        check_inputs()
        OUT.mkdir(exist_ok=True, parents=True)
        SPLIT.parent.mkdir(exist_ok=True, parents=True)
        selected = choose_campaigns()
        stats = cache_stats(selected)
        diagnostics(selected, stats)
        verify(selected)
        selected.to_csv(SPLIT, index=False)
    else:
        raise SystemExit("Usage: python scripts/prepare_bat.py [--check]")
