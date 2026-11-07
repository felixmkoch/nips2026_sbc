"""Figure 2: PID-W vs. GM-MPC L0 / L3 on two development scenarios (from results/, see evaluate.py).

One row per scenario. Left: zone air temperature (line = mean over zones, shade = min-max)
against the active band (narrow = occupied comfort band, wide = setback band; days without
occupants, e.g. holidays, are drawn as setback). Right: cumulative regret over the window.

Usage: python plot_trajectories.py [--days 7] [--range]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.dates as mdates  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

ROOT = Path(__file__).resolve().parent
INK, INK2, GRID, BAND = "#0b0b0b", "#52514e", "#e4e3df", "#dedcd6"
COMFORT, ECO = (294.0, 297.0), (289.0, 298.0)


def load(run_dir: Path, n: int):
    df = pd.read_csv(next(run_dir.glob("*/timeseries.csv"))).iloc[:n]
    t = pd.to_datetime(df.timestamp)
    Z = df.filter(like="_temp").to_numpy() - 273.15
    return df, t, Z


def active_band(df, t):
    """Comfort band during scheduled hours of days on which anybody was present."""
    day = t.dt.date
    present = df.groupby(day.values)["occupancy"].transform("max").to_numpy() > 0
    occ = present & (t.dt.weekday < 5).to_numpy() & (t.dt.hour >= 6).to_numpy() & (t.dt.hour < 19).to_numpy()
    lo = np.where(occ, COMFORT[0], ECO[0]) - 273.15
    hi = np.where(occ, COMFORT[1], ECO[1]) - 273.15
    return lo, hi


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--scenarios", nargs="+", default=["building_train_1/fairbanks_1",
                                                         "building_train_8/phoenix_4"])
    ap.add_argument("--days", type=float, default=7)
    ap.add_argument("--base", default="pid_water")
    ap.add_argument("--levels", nargs="+", default=["L0", "L3"])
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", default=None, help="default: <results>/report/fig_trajectories")
    ap.add_argument("--range", action="store_true", help="also show the min-max range over zones")
    args = ap.parse_args()
    args.out = args.out or str(args.results / "report" / "fig_trajectories")
    # same colors as the bar chart in loso_report.py
    level_col = {"L0": "#6250d6", "L1": "#2a78d6", "L2": "#eb6834", "L3": "#1baf7a"}
    runs = [(args.base, "#7a7974", "PID-W (baseline)")] + \
           [(lv, level_col[lv], f"GM-MPC {lv} (ours)") for lv in args.levels]
    n = int(args.days * 288)

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(len(args.scenarios), 2, figsize=(7.2, 1.75 * len(args.scenarios) + 0.5),
                             squeeze=False, gridspec_kw={"width_ratios": [2.4, 1]})
    for r, scen in enumerate(args.scenarios):
        axT, axR = axes[r]
        for ax in (axT, axR):
            ax.grid(True, color=GRID, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
        finals = []
        for i, (pol, col, lab) in enumerate(runs):
            df, t, Z = load(args.results / pol / scen, n)
            if i == 0:
                lo, hi = active_band(df, t)
                axT.fill_between(t, lo, hi, step="post", color=BAND, lw=0, zorder=0)
                axT.step(t, lo, where="post", color=INK2, lw=0.6, ls="--", zorder=1)
                axT.step(t, hi, where="post", color=INK2, lw=0.6, ls="--", zorder=1)
            if args.range:
                axT.fill_between(t, Z.min(1), Z.max(1), color=col, alpha=0.14, lw=0, zorder=2)
            axT.plot(t, Z.mean(1), color=col, lw=1.2, zorder=3)
            cum = (-df["reward"]).cumsum()          # cumulative regret (= negative reward)
            axR.plot(t, cum, color=col, lw=1.5)
            finals.append((cum.iloc[-1], t.iloc[-1], col))
        b, w = scen.split("/")
        title = f"{b.replace('building_train_', 'Building ')}, {w.rsplit('_', 1)[0].capitalize()}"
        axT.set_title(title, loc="left", fontsize=8.5, weight="bold")
        axT.set_ylabel("zone air temp. [°C]")
        axR.set_ylabel("cumulative regret")
        for ax in (axT, axR):
            ax.xaxis.set_major_locator(mdates.DayLocator(interval=1 if ax is axT else 2))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%a" if ax is axT else "%a"))
        axR.margins(x=0.15)
        # end labels, pushed apart so that close final values do not overlap
        lo_y, hi_y = axR.get_ylim()
        gap = 0.09 * (hi_y - lo_y)
        placed = []
        for val, tx, col in sorted(finals, key=lambda f: -f[0]):
            y = val if not placed else min(val, placed[-1] - gap)
            placed.append(y)
            axR.annotate(f"{val:.1f}", (tx, val), xytext=(tx + pd.Timedelta("4h"), y), textcoords="data",
                         va="center", ha="left", color=col, fontsize=7,
                         xycoords="data", annotation_clip=False)
    fig.align_ylabels(axes[:, 0])
    fig.align_ylabels(axes[:, 1])
    handles = [Line2D([], [], color=c, lw=1.5) for _, c, _ in runs]
    labels = [lab for *_, lab in runs]
    if args.range:
        handles.append(Patch(color=runs[0][1], alpha=0.14))
        labels.append("range over zones")
    handles.append(Patch(facecolor=BAND, edgecolor=INK2, ls="--", lw=0.6))
    labels.append("active band (narrow: occupied, wide: setback)")
    fig.legend(handles, labels, loc="lower center", ncol=4, frameon=False, fontsize=7.5,
               bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.06, 1, 1), h_pad=0.6, w_pad=1.0)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(f"{args.out}.pdf", bbox_inches="tight")
    print(f"{args.out}.pdf")


if __name__ == "__main__":
    main()
