"""Fit the energy/carbon proxy of the MPC cost (models/energy.json).

The reward only reports building-level energy cost and carbon, so the weighted penalty
0.2 E + 0.2 C per step is regressed (non-negative least squares) on physics-shaped terms:

    flow    = damper * fan * sqrt(p / 2000)
    gas     = reheat * flow * max(T_water - T_supply, 0) / 50     summed over zones / n_AHU
    cool    = flow * max(T_mixed - T_supply, 0) / 10              summed over zones / n_AHU
    fan     = flow * p / 1000                                     summed over zones / n_AHU
    + hot-water loop terms (on, loop dT, pump dp) and an intercept; these are not MPC decisions.

The MPC uses the first three coefficients (cooling scaled by cool_scale = 0.5).

Usage: python fit_energy.py --data data/excitation
"""

from __future__ import annotations

import argparse
import glob
import json
import pickle
from pathlib import Path

import numpy as np
from scipy.optimize import nnls

from utils.features import FIDX, ZoneFeatureMap

ROOT = Path(__file__).resolve().parent
NAMES = ["gas", "cool", "fan", "hws_on", "hws_loop", "hws_dp", "intercept"]


def zone_terms(x, n_ahu, T_mean=295.0, T_std=5.0):
    """x [T, V, F] features -> [T, 3] (gas, cool, fan) summed over zones / n_AHU."""
    g = lambda n: x[..., FIDX[n]].astype(np.float64)  # noqa: E731
    damper, reheat = (g("damper") + 1) / 2, (g("reheat") + 1) / 2
    T_mix = g("ahu_recirc") * (g("T_group") * T_std + T_mean) + (1 - g("ahu_recirc")) * g("T_out")
    flow = damper * g("ahu_fan") * np.sqrt(np.clip(g("ahu_sp"), 0, None) / 2000.0)
    gas = reheat * flow * np.clip(g("hws_T") - g("ahu_sat"), 0, None) / 50.0
    cool = flow * np.clip(T_mix - g("ahu_sat"), 0, None) / 10.0
    fan = flow * g("ahu_sp") / 1000.0
    return np.stack([gas, cool, fan], -1).sum(1) / n_ahu


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "excitation"))
    ap.add_argument("--out", default=str(ROOT / "models" / "energy.json"))
    args = ap.parse_args()
    X, y = [], []
    for f in sorted(glob.glob(str(Path(args.data) / "*.npz"))):
        d = np.load(f)
        meta = pickle.load(open(f.replace(".npz", ".meta.pkl"), "rb"))
        zm = ZoneFeatureMap(meta)
        x = zm.extract(d["obs"][1:])                            # state after each action
        fields = list(d["reward_fields"])
        y.append(0.2 * d["rew"][:, fields.index("normalized_energy_cost")]
                 + 0.2 * d["rew"][:, fields.index("normalized_carbon_emission")])
        hws_on = (x[:, 0, FIDX["hws_run"]] > 0).astype(float)
        loop = hws_on * np.clip(x[:, 0, FIDX["hws_T"]] - x[:, 0, FIDX["T_out"]], 0, None) / 50
        dp = d["obs"][1:, list(meta["observation_field_names"]).index("hws_differential_pressure_sensor")] / 10
        X.append(np.column_stack([zone_terms(x, len(zm.ahu_ids)), hws_on, loop, dp, np.ones(len(x))]))
    X, y = np.concatenate(X), np.concatenate(y)
    coef, _ = nnls(X, y)
    r2 = 1 - np.sum((y - X @ coef) ** 2) / np.sum((y - y.mean()) ** 2)
    print(dict(zip(NAMES, np.round(coef, 5))), f"R2={r2:.3f}")
    json.dump({"names": NAMES, "coef": coef.tolist(), "r2": r2}, open(args.out, "w"), indent=2)


if __name__ == "__main__":
    main()
