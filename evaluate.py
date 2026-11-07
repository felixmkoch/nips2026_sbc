"""Run GM-MPC (L0-L3) or a starter-kit baseline on the development scenarios.

Scores come from the kit's own evaluator, so they are identical to
`python -m smart_buildings.evaluate`. By default GM-MPC uses the leave-one-station-out
model of the scenario's station (models/gm_loso_<station>.pt), i.e. the station was
never seen during pretraining.

Usage:
  python evaluate.py --policy L3                                  # all 30 scenarios
  python evaluate.py --policy L0 L3 pid_water --stations fairbanks --workers 6
  python evaluate.py --policy L3 --model models/gm_all.pt --scenarios building_train_1/fairbanks_1
Results: results/<policy>/<building>/<weather>/<policy>/ (timeseries.csv, reward_components.csv, ...)
"""

from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import time
import traceback
from pathlib import Path

from utils.kit import FOLDS, KIT, STEPS, enter_kit, scenarios, station

ROOT = Path(__file__).resolve().parent
BASELINES = ["bang_bang", "fixed_setpoint", "pid", "pid_water"]


def run(job):
    enter_kit()
    import smart_buildings.evaluate as ev
    from utils.mpc import LEVELS, GMMPCPolicy

    pol, scen = job["policy"], job["scenario"]
    try:
        if pol in LEVELS:
            model = job["model"] or str(ROOT / "models" / f"gm_loso_{station(scen)}.pt")

            class Policy(GMMPCPolicy):
                name = pol

                def __init__(self, meta, spec):
                    super().__init__(meta, spec, model_path=model, **LEVELS[pol])
        else:
            Policy = ev.POLICY_MAP[pol]
        t0 = time.time()
        out = ev.evaluate_policy_for_config(Path(job["results"]) / pol / scen,
                                            KIT / "smart_buildings" / "training_scenarios" / scen,
                                            pol, Policy, job["steps"])
        return {"policy": pol, "scenario": scen, "total": out.get("total_reward"),
                "score": abs(out.get("total_reward")) / job["steps"], "wall_s": round(time.time() - t0)}
    except Exception:
        return {"policy": pol, "scenario": scen, "error": traceback.format_exc()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--policy", nargs="+", default=["L3"], help="L0-L3 and/or " + ", ".join(BASELINES))
    ap.add_argument("--stations", nargs="*", default=FOLDS)
    ap.add_argument("--scenarios", nargs="*", default=None, help="overrides --stations")
    ap.add_argument("--model", default=None, help="one GM for all scenarios (default: LOSO model)")
    ap.add_argument("--steps", type=int, default=STEPS)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--results", default=str(ROOT / "results"))
    args = ap.parse_args()
    model = str(Path(args.model).resolve()) if args.model else None
    scens = args.scenarios or scenarios(args.stations)
    jobs = [dict(policy=p, scenario=s, model=model, steps=args.steps, results=str(Path(args.results).resolve()))
            for p in args.policy for s in scens]
    print(f"{len(jobs)} runs", flush=True)
    rows = []
    with mp.Pool(min(args.workers, len(jobs))) as pool:
        for r in pool.imap_unordered(run, jobs):
            rows.append(r)
            if "error" in r:
                print(f"FAIL {r['policy']} {r['scenario']}\n{r['error']}", flush=True)
            else:
                print(f"{r['policy']:15s} {r['scenario']:32s} total={r['total']:9.1f} "
                      f"score={r['score']:.4f} {r['wall_s']}s", flush=True)
    Path(args.results).mkdir(parents=True, exist_ok=True)
    stamp = time.strftime("%Y%m%d-%H%M%S")
    json.dump(rows, open(Path(args.results) / f"runs_{stamp}.json", "w"), indent=1)


if __name__ == "__main__":
    main()
