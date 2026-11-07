"""Pretraining data: one year of multi-mode excitation per source building (data/sources.csv).

Every actuator (zone damper / reheat, AHU setpoints, recirculation, hot water) gets its own
excitation signal. The year is cut into segments of 1-5 days, each with one mode:
  fast    (p=0.35) ramps between the action limits, hold 1-8 steps, ramp 2-16 steps
  slow    (p=0.25) same, hold 12-96 steps, ramp 12-48 steps
  regime  (p=0.20) fast ramps on the zones, plant setpoints held at random levels for 6-24 h
  float   (p=0.20) fast ramps, all AHUs and the pump off for the first 6-60 h
On/off commands are switched in every mode (on 2-24 h, off 10 min-3 h).
Weather: station of the building, shifted by offset_K, with a random convection coefficient.

Usage: python generate_data.py --workers 8            (~2.4 GB, a few hours on 8 cores)
       python generate_data.py --only building_0711 --days 7
"""

from __future__ import annotations

import argparse
import multiprocessing as mp
import pickle
import time
import traceback
from pathlib import Path

import numpy as np
import pandas as pd

from utils.kit import make_env, plant_indices, shifted_csv

ROOT = Path(__file__).resolve().parent
DAY = 288
MODES, MODE_P = ["fast", "slow", "regime", "float"], [0.35, 0.25, 0.20, 0.20]
ON_STEPS, OFF_STEPS = (24, 288), (2, 36)
REWARD_FIELDS = ("agent_reward", "productivity_reward", "electricity_energy_cost", "natural_gas_energy_cost",
                 "carbon_emitted", "normalized_productivity_regret", "normalized_energy_cost",
                 "normalized_carbon_emission")


def ramp_piece(rng, n, hold, ramp, start=None):
    """Hold at one action limit, ramp linearly to the other, repeat."""
    out = np.empty(n, dtype=np.float32)
    level = rng.choice([-1.0, 1.0]) if start is None else start
    i, h = 0, int(rng.integers(1, hold[1] + 1))
    while i < n:
        out[i:i + h] = level
        i += h
        r = int(rng.integers(ramp[0], ramp[1] + 1))
        seg = np.linspace(level, -level, r + 1, dtype=np.float32)[1:]
        out[i:i + r] = seg[: max(0, min(r, n - i))]
        i += r
        level = -level
        h = int(rng.integers(hold[0], hold[1] + 1))
    return out


def onoff_signal(rng, n):
    out = np.empty(n, dtype=np.int32)
    on, i = rng.random() < 0.9, 0
    while i < n:
        lo, hi = ON_STEPS if on else OFF_STEPS
        d = int(rng.integers(lo, hi + 1))
        out[i:i + d] = int(on)
        i += d
        on = not on
    return out


def excitation(rng, T, n_c, n_d, plant_c):
    """Continuous [T, n_c] and discrete [T, n_d] excitation, segment by segment."""
    cont = np.zeros((T, n_c), np.float32)
    disc = np.ones((T, n_d), np.int32)
    modes = np.empty(T, dtype="<U6")
    t = 0
    while t < T:
        n = min(int(rng.integers(1, 6)) * DAY, T - t)
        mode = rng.choice(MODES, p=MODE_P)
        modes[t:t + n] = mode
        hold, ramp = ((12, 96), (12, 48)) if mode == "slow" else ((1, 8), (2, 16))
        for j in range(n_c):
            cont[t:t + n, j] = ramp_piece(rng, n, hold, ramp)
        if mode == "regime":
            s = t
            while s < t + n:
                m = min(int(rng.integers(72, 289)), t + n - s)
                cont[s:s + m, plant_c] = rng.uniform(-1, 1, size=len(plant_c)).astype(np.float32)
                s += m
        for j in range(n_d):
            disc[t:t + n, j] = onoff_signal(rng, n)
        if mode == "float":
            disc[t:t + min(int(rng.integers(72, 721)), n), :] = 0
        t += n
    return cont, disc, modes


def run_job(job):
    out = Path(job["out"]) / f"{job['building']}__{job['wname']}.npz"
    if out.exists():
        return f"skip {out.name}"
    try:
        t0 = time.time()
        weather = {"name": job["wname"], "weather_csv": shifted_csv(job["station"], job["offset_K"]),
                   "convection_coefficient": job["convection"], "start_timestamp": "2023-01-01 06:00"}
        env, meta, n_c, n_d = make_env(ROOT / "data" / "buildings" / f"{job['building']}.yaml",
                                       weather, ROOT / "work" / "scenarios")
        rng = np.random.default_rng(job["seed"])
        T = job["steps"]
        cont, disc, modes = excitation(rng, T, n_c, n_d, plant_indices(meta))
        obs0, _ = env.reset()
        obs = np.empty((T + 1, len(obs0)), dtype=np.float32)
        obs[0] = obs0
        rew = np.zeros((T, len(REWARD_FIELDS)), dtype=np.float32)
        for t in range(T):
            obs[t + 1], _, term, trunc, _ = env.step({"continuous_action": cont[t], "discrete_action": disc[t]})
            _, rr = env.get_reward_info_and_response()
            rew[t] = [getattr(rr, "agent_reward_value" if k == "agent_reward" else k) for k in REWARD_FIELDS]
            if term or trunc:
                T = t + 1
                break
        np.savez_compressed(out, obs=obs[: T + 1], cont=cont[:T], disc=disc[:T], rew=rew[:T],
                            modes=modes[:T], reward_fields=np.array(REWARD_FIELDS))
        with open(out.with_suffix(".meta.pkl"), "wb") as f:
            pickle.dump({k: v for k, v in meta.items() if k != "floor_plan"}, f)
        return f"done {out.name}: {T} steps, {time.time() - t0:.0f}s"
    except Exception:
        return f"FAIL {out.name}\n{traceback.format_exc()}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, default=ROOT / "data" / "excitation")
    ap.add_argument("--days", type=int, default=364)
    ap.add_argument("--only", nargs="*", default=None, help="subset of source buildings")
    ap.add_argument("--workers", type=int, default=8)
    args = ap.parse_args()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    src = pd.read_csv(ROOT / "data" / "sources.csv")
    if args.only:
        src = src[src.building.isin(args.only)]
    jobs = []
    for r in src.itertuples():
        sign = "p" if r.offset_K >= 0 else "m"
        jobs.append(dict(building=r.building, station=r.station, offset_K=int(r.offset_K),
                         convection=float(r.convection), seed=int(r.seed), steps=args.days * DAY,
                         wname=f"{r.station}_y{sign}{abs(r.offset_K)}_c{r.convection:g}", out=str(args.out)))
    print(f"{len(jobs)} source buildings -> {args.out}", flush=True)
    with mp.Pool(min(args.workers, len(jobs))) as pool:
        for msg in pool.imap_unordered(run_job, jobs):
            print(msg, flush=True)


if __name__ == "__main__":
    main()
