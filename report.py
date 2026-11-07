"""Table 1 and the score figure from results/ (see evaluate.py).

Score = |total reward| / steps, averaged over the scenarios of a station (lower is better).
Baselines that were not re-run are taken from the kit's baseline_returns.json.

Usage: python report.py [--results results] [--out results/report]
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from utils.kit import FOLDS, KIT, STEPS, scenarios, station  # noqa: E402

ROOT = Path(__file__).resolve().parent
BASE = ["bang_bang", "fixed_setpoint", "pid", "pid_water"]
OURS = ["L0", "L1", "L2", "L3"]
SHORT = {"bang_bang": "Bang-bang", "fixed_setpoint": "Fixed", "pid": "PID", "pid_water": "PID-W"}
COL = {"pid": "#b7b6b1", "pid_water": "#7a7974", "L0": "#6250d6", "L1": "#2a78d6", "L2": "#eb6834", "L3": "#1baf7a"}


def collect(results):
    kit = json.load(open(KIT / "baseline_returns.json"))
    rows = []
    for s in scenarios():
        for m in BASE + OURS:
            f = list((results / m / s).glob("*/reward_components.csv"))
            if f:
                d = pd.read_csv(f[0])
                total = d.agent_reward.sum()
                comp = {"comfort": 0.6 * d.normalized_productivity_regret.sum(),
                        "energy": -0.2 * d.normalized_energy_cost.sum(),
                        "carbon": -0.2 * d.normalized_carbon_emission.sum()}
            elif m in BASE:
                total, comp = kit[s][m], {}
            else:
                continue
            rows.append({"scenario": s, "station": station(s), "method": m, "score": abs(total) / STEPS,
                         **{k: abs(v) / STEPS for k, v in comp.items()}})
    return pd.DataFrame(rows)


def score_table(df):
    methods = [m for m in BASE + OURS if m in set(df.method)]
    t = df.pivot_table(index="station", columns="method", values="score")[methods]
    t.loc["overall"] = df.groupby("method").score.mean()[methods]
    return t


def to_latex(t, path):
    cols = list(t.columns)
    nb, no = sum(c in BASE for c in cols), sum(c in OURS for c in cols)
    lines = [r"\begin{tabular}{l" + "r" * len(cols) + "}", r"\toprule",
             r"\multirow{2}{*}{Station} & \multicolumn{%d}{c}{Baselines} & \multicolumn{%d}{c}{GM-MPC (ours)} \\"
             % (nb, no), r"\cmidrule(lr){2-%d} \cmidrule(lr){%d-%d}" % (nb + 1, nb + 2, nb + no + 1),
             " & " + " & ".join(SHORT.get(c, c) for c in cols) + r" \\", r"\midrule"]
    for idx, row in t.iterrows():
        cells = [(r"\textbf{%.4f}" if np.isclose(v, row.min()) else "%.4f") % v for v in row.values]
        if idx == "overall":
            lines.append(r"\midrule")
        lines.append(("Overall" if idx == "overall" else idx.capitalize()) + " & " + " & ".join(cells) + r" \\")
    Path(path).write_text("\n".join(lines + [r"\bottomrule", r"\end{tabular}"]) + "\n", encoding="utf-8")


def fig_scores(t, path):
    methods = [m for m in ["pid", "pid_water"] + OURS if m in t.columns]
    groups = [g for g in FOLDS if g in t.index] + ["overall"]
    x, w = np.arange(len(groups)), 0.8 / len(methods)
    plt.rcParams.update({"font.size": 8})
    fig, ax = plt.subplots(figsize=(7.2, 2.6))
    for i, m in enumerate(methods):
        ax.bar(x + (i - (len(methods) - 1) / 2) * w, t.loc[groups, m], w * 0.92, color=COL[m],
               label=SHORT.get(m, f"GM-MPC {m}"), zorder=2)
    ax.set_xticks(x, [g.capitalize() for g in groups])
    ax.set_ylabel("mean regret per step")
    ax.grid(True, axis="y", color="#e4e3df", lw=0.5, zorder=0)
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(ncol=len(methods), frameon=False, loc="upper center", bbox_to_anchor=(0.5, 1.18))
    fig.tight_layout()
    fig.savefig(path, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--results", type=Path, default=ROOT / "results")
    ap.add_argument("--out", type=Path, default=ROOT / "results" / "report")
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    df = collect(args.results)
    df.to_csv(args.out / "scores.csv", index=False)
    t = score_table(df)
    print(t.round(4).to_string())
    to_latex(t, args.out / "table_scores.tex")
    fig_scores(t, args.out / "fig_scores.pdf")

    # per-scenario comparison against the best baseline of that scenario
    p = df.pivot_table(index="scenario", columns="method", values="score")
    best = p[[m for m in BASE if m in p]].min(1)
    for m in [m for m in OURS if m in p]:
        ok = p[m].notna()
        print(f"{m}: better than the best baseline in {(p[m] < best)[ok].sum()}/{ok.sum()} scenarios, "
              f"{100 * (1 - p[m][ok].mean() / p['pid_water'][ok].mean()):.1f} % below PID-W")
    comp = df[df.method.isin(OURS)].groupby("method")[["comfort", "energy", "carbon"]].mean()
    if len(comp):
        print("\nmean regret per step by component\n" + comp.round(4).to_string())


if __name__ == "__main__":
    main()
