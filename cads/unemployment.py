"""How did unemployment in India change with the lockdown of spring 2020?"""

import hashlib
import io
import urllib.error
import urllib.request
import zipfile

import matplotlib.dates as mdates
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon

from .common import BLUE, DATA, ORANGE, SEED, SOFT, save_figure, save_json

SOURCE = "https://www.kaggle.com/api/v1/datasets/download/gokulrajkmv/unemployment-in-india"
MEMBER = "Unemployment in India.csv"
SHA256 = "e7a4cc847297edc033610082a6b333f0fe56e9e74d01384da474bd13ec5d5891"

BEFORE = ("2019-05", "2020-02")
LOCKDOWN = ("2020-04", "2020-05")


def fetch():
    """Returns the local copy, downloading it on first use. The file must match the known checksum."""
    path = DATA / "downloads" / "unemployment.csv"
    if path.exists():
        content = path.read_bytes()
    else:
        try:
            with urllib.request.urlopen(SOURCE, timeout=30) as response:
                archive = zipfile.ZipFile(io.BytesIO(response.read()))
        except (urllib.error.URLError, TimeoutError, zipfile.BadZipFile) as error:
            raise SystemExit(f"Could not download the unemployment data: {error}\nSave '{MEMBER}' from {SOURCE} as {path}") from error
        content = archive.read(MEMBER)
    if hashlib.sha256(content).hexdigest() != SHA256:
        raise SystemExit(f"{path} is not the version this study was written for. Delete it and run again.")
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(content)
    return path


def load(path):
    data = pd.read_csv(path).dropna(how="all")
    data.columns = ["region", "month", "frequency", "rate", "employed", "participation", "area"]
    data["month"] = pd.to_datetime(data["month"].str.strip(), format="%d-%m-%Y").dt.to_period("M")
    # rate = unemployed / (unemployed + employed), so the head count follows from the two columns given.
    data["unemployed"] = data["employed"] * data["rate"] / (100 - data["rate"])
    return data[["region", "area", "month", "rate", "employed", "unemployed"]]


def pooled_rate(data, by):
    """Unemployment rate of a group as a whole, so that large states count for more than small ones."""
    totals = data.groupby(by)[["employed", "unemployed"]].sum()
    return 100 * totals["unemployed"] / totals.sum(axis=1)


def compare_periods(data):
    """Rate per state before and during the lockdown, for states with data in both periods."""
    periods = {}
    for name, (first, last) in {"before": BEFORE, "lockdown": LOCKDOWN}.items():
        periods[name] = pooled_rate(data[data["month"].between(pd.Period(first, "M"), pd.Period(last, "M"))], "region")
    table = pd.DataFrame(periods).dropna()
    table["change"] = table["lockdown"] - table["before"]
    return table.sort_values("change", ascending=False)


def run():
    data = load(fetch())
    monthly = pooled_rate(data, ["month", "area"]).unstack()
    monthly["All"] = pooled_rate(data, "month")
    states = compare_periods(data)

    rng = np.random.default_rng(SEED)
    changes = states["change"].to_numpy()
    medians = np.median(rng.choice(changes, (5000, len(changes))), axis=1)

    results = {
        "rows": len(data), "regions": data["region"].nunique(),
        "first_month": str(data["month"].min()), "last_month": str(data["month"].max()),
        "monthly_rate": {str(month): row.to_dict() for month, row in monthly.iterrows()},
        "states_compared": len(states),
        "states_with_increase": int((changes > 0).sum()),
        "median_change_points": np.median(changes),
        "median_change_95_interval": np.percentile(medians, [2.5, 97.5]),
        "wilcoxon_p": float(f"{wilcoxon(changes).pvalue:.1e}"),
        "states": states.to_dict("index"),
    }
    save_json("unemployment", results)
    draw(monthly, states)
    return results


def draw(monthly, states):
    figure, axes = plt.subplots(1, 2, figsize=(13, 6), width_ratios=[1.15, 1], layout="constrained")
    dates = monthly.index.to_timestamp()
    axes[0].axvspan(pd.Timestamp("2020-03-25"), pd.Timestamp("2020-05-31"), color="#f0efec", zorder=0)
    axes[0].annotate("National lockdown\n25 Mar to 31 May", (pd.Timestamp("2020-03-20"), 27), ha="right", va="top", color=SOFT, fontsize=9)
    # Monthly figures are drawn at mid-month, so they line up with the dates of the lockdown.
    for area, color in {"Urban": BLUE, "Rural": ORANGE}.items():
        axes[0].plot(dates + pd.Timedelta(days=14), monthly[area], color=color, linewidth=2, marker="o", markersize=5, label=area)
    axes[0].legend(frameon=False, loc="upper left")
    axes[0].xaxis.set_major_locator(mdates.MonthLocator(interval=2))
    axes[0].xaxis.set_major_formatter(mdates.DateFormatter("%b %Y"))
    axes[0].set(title="Unemployment rate, all surveyed states pooled", ylabel="Rate (%)", ylim=(0, 28))

    states = states[::-1]
    positions = range(len(states))
    axes[1].hlines(positions, states["before"], states["lockdown"], color="#c3c2b7", linewidth=2)
    axes[1].scatter(states["before"], positions, color=SOFT, s=32, marker="s", label="May 2019 to Feb 2020", zorder=3)
    axes[1].scatter(states["lockdown"], positions, color=BLUE, s=36, label="Apr and May 2020", zorder=3)
    axes[1].set_yticks(positions, states.index, fontsize=8)
    axes[1].set_ylim(-0.8, len(states) - 0.2)
    axes[1].grid(axis="y", visible=False)
    axes[1].legend(frameon=False, loc="lower right")
    axes[1].set(title="By state, largest increase first", xlabel="Rate (%)", xlim=(0, None))
    save_figure("unemployment", "unemployment", figure)
