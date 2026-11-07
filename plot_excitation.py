"""Figure 1: short simulation illustrating the four excitation modes.

One source building, mild weather (Denver, mid-March). After a warm-up day of fast ramps,
four consecutive 12-hour blocks: fast ramps, slow ramps, regime block, free floating
(8 h all AHUs and pump off, then 4 h fast ramps). Signals come from the pretraining
generator (generate_data.ramp_piece); for the figure only, the slow block uses shorter
holds (1-3 h, ramps 1-2 h) so that a 12-hour excerpt shows several transitions.

Usage: python plot_excitation.py
"""

import argparse
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from generate_data import ramp_piece
from utils.features import FIDX, ZoneFeatureMap
from utils.kit import WEATHER, make_env, plant_indices

ROOT = Path(__file__).resolve().parent

BLOCK = 144                          # 12 h of 5-min steps
WARMUP = 288
MODES = ["fast", "slow", "regime", "float"]
TITLES = {"fast": "(a) Fast ramps", "slow": "(b) Slow ramps", "regime": "(c) Regime block",
          "float": "(d) Free floating"}


def build_actions(rng, n_c, n_d, plant_c):
    T = WARMUP + 4 * BLOCK
    cont = np.zeros((T, n_c), np.float32)
    disc = np.ones((T, n_d), np.int32)
    for j in range(n_c):
        cont[:WARMUP, j] = ramp_piece(rng, WARMUP, (1, 8), (2, 16))
    for b, mode in enumerate(MODES):
        s = WARMUP + b * BLOCK
        sl = slice(s, s + BLOCK)
        for j in range(n_c):
            if mode == "slow":
                cont[sl, j] = ramp_piece(rng, BLOCK, (12, 36), (12, 24))
            else:
                cont[sl, j] = ramp_piece(rng, BLOCK, (1, 8), (2, 16))
        if mode == "regime":
            levels = rng.uniform(-0.6, 0.9, size=len(plant_c)).astype(np.float32)
            cont[sl, plant_c] = levels
        if mode == "float":
            disc[s:s + 96, :] = 0                       # 8 h off, then 4 h recovery
    return cont, disc


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--building", default=str(ROOT / "data" / "buildings" / "building_0711.yaml"))
    ap.add_argument("--station", default="denver")
    ap.add_argument("--start", default="2023-03-12 06:00")
    ap.add_argument("--seed", type=int, default=7)
    ap.add_argument("--out", default=str(ROOT / "results" / "report" / "fig_excitation"))
    args = ap.parse_args()
    args.out = str(Path(args.out).resolve())
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)

    ref = yaml.safe_load(open(WEATHER / f"{args.station}_1.yaml"))
    weather = {"name": f"{args.station}_demo", "weather_csv": f"csv/{args.station}.csv",
               "convection_coefficient": ref["convection_coefficient"], "start_timestamp": args.start}
    env, meta, n_c, n_d = make_env(args.building, weather, ROOT / "work" / "demo")
    plant_c = plant_indices(meta)
    rng = np.random.default_rng(args.seed)
    cont, disc = build_actions(rng, n_c, n_d, plant_c)

    obs, _ = env.reset()
    O, ts = [], []
    for t in range(len(cont)):
        ts.append(env.building.current_timestamp)
        obs, *_ = env.step({"continuous_action": cont[t], "discrete_action": disc[t]})
        O.append(obs)
    O = np.array(O)
    plot(meta, O, cont, disc, pd.to_datetime([str(x) for x in ts]), args.out)


def plot(meta, O, cont, disc, ts, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.dates as mdates
    import matplotlib.pyplot as plt
    from matplotlib.patches import Patch

    INK, INK2, GRID, OFF = "#0b0b0b", "#52514e", "#e4e3df", "#ecebe7"
    C_DAMPER, C_REHEAT, C_PRESS, C_TOUT = "#2a78d6", "#eb6834", "#1baf7a", "#8a8984"
    zm = ZoneFeatureMap(meta)
    x = zm.extract(O)
    Tz = x[..., FIDX["T"]] * zm.T_std + zm.T_mean - 273.15
    To = x[:, 0, FIDX["T_out"]] - 273.15
    fast = slice(WARMUP, WARMUP + BLOCK)
    z = int(np.argmax(Tz[fast].std(0)))                    # zone with the clearest response
    k = zm.zone_ahu[z]
    press = list(meta["pressure_indices"])[k]

    plt.rcParams.update({"font.size": 8, "axes.edgecolor": GRID, "axes.labelcolor": INK2,
                         "xtick.color": INK2, "ytick.color": INK2, "text.color": INK})
    fig, axes = plt.subplots(2, 4, figsize=(7.2, 3.6), facecolor="white", sharey="row",
                             gridspec_kw={"height_ratios": [1.15, 1]})
    for b, mode in enumerate(MODES):
        sl = slice(WARMUP + b * BLOCK, WARMUP + (b + 1) * BLOCK)
        t = ts[sl]
        off = disc[sl, k] == 0
        on = np.where(off, np.nan, 1.0)
        a1, a2 = axes[0, b], axes[1, b]
        for ax in (a1, a2):
            ax.grid(True, color=GRID, lw=0.5)
            ax.spines[["top", "right"]].set_visible(False)
            if off.any():
                ax.axvspan(t[np.argmax(off)], t[len(off) - np.argmax(off[::-1]) - 1], color=OFF, lw=0, zorder=0)
            ax.xaxis.set_major_locator(mdates.HourLocator(byhour=range(0, 24, 3)))
            ax.xaxis.set_major_formatter(mdates.DateFormatter("%H:%M"))
            ax.set_xlim(t[0], t[-1])
        a1.plot(t, on * (cont[sl, zm.damper_act[z]] + 1) / 2, color=C_DAMPER, lw=1.1, label="zone damper")
        a1.plot(t, on * (cont[sl, zm.reheat_act[z]] + 1) / 2, color=C_REHEAT, lw=1.1, label="zone reheat valve")
        a1.plot(t, on * (cont[sl, press] + 1) / 2, color=C_PRESS, lw=1.6, label="AHU static pressure")
        a1.set_ylim(-0.05, 1.05)
        a1.set_title(TITLES[mode], fontsize=8.5, loc="left", weight="bold")
        a1.tick_params(labelbottom=False)
        a2.plot(t, To[sl], color=C_TOUT, lw=1.0, ls="--", label="outdoor air")
        a2.plot(t, Tz[sl, z], color=INK, lw=1.4, label="zone air")
        a2.tick_params(axis="x", labelsize=7)
    axes[0, 0].set_ylabel("command [0–1]")
    axes[1, 0].set_ylabel("temperature [°C]")
    fig.align_ylabels(axes[:, 0])
    fig.supxlabel("time of day", fontsize=8, color=INK2, y=0.115)
    h1, l1 = axes[0, 0].get_legend_handles_labels()
    h2, l2 = axes[1, 0].get_legend_handles_labels()
    fig.legend(h1 + h2 + [Patch(color=OFF)], l1 + l2 + ["AHU off"], loc="lower center", ncol=6,
               frameon=False, fontsize=7.5, bbox_to_anchor=(0.5, 0.0))
    fig.tight_layout(rect=(0, 0.1, 1, 1), w_pad=0.5, h_pad=0.5)
    fig.savefig(f"{out}.pdf", facecolor="white", bbox_inches="tight")
    print(f"{out}.pdf  (zone {zm.zone_ids[z]}, AHU {k})")


if __name__ == "__main__":
    main()
