"""Package GM-MPC for the Kaggle inference server (blind test set).

Writes gm_mpc_submission.zip with
  submission_policy.py   get_policy("L0" | ... | "L3") -> policy class
  utils/                 GM-MPC code
  models/                gm_all.pt (GM pretrained on all six stations), energy.json
If the MPC fails on a building, the policy falls back to the kit's PID baseline.

In the notebook:
    sys.path.insert(0, "<unzipped folder>")
    from submission_policy import get_policy
    SmartBuildingsInferenceServer(get_policy("L3")).run()

Usage: python kaggle_package.py [--model models/gm_all.pt]
"""

import argparse
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent

POLICY = '''import os
import sys
import traceback

_HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, _HERE)


def get_policy(level):
    from utils.mpc import LEVELS, GMMPCPolicy

    class Policy:
        def __init__(self, building_meta_data, action_spec):
            self.meta, self.fallback = building_meta_data, False
            try:
                self.policy = GMMPCPolicy(building_meta_data, action_spec,
                                          model_path=os.path.join(_HERE, "models", "gm.pt"),
                                          energy_path=os.path.join(_HERE, "models", "energy.json"),
                                          **LEVELS[level])
            except Exception:
                traceback.print_exc()
                self._use_fallback()

        def _use_fallback(self):
            from smart_buildings.baselines.pid import PIDPolicy
            self.policy, self.fallback = PIDPolicy(self.meta, None), True

        def get_action(self, obs):
            try:
                return self.policy.get_action(obs)
            except Exception:
                if self.fallback:
                    raise
                traceback.print_exc()
                self._use_fallback()
                return self.policy.get_action(obs)

    Policy.__name__ = f"GMMPC_{level}"
    return Policy
'''


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=str(ROOT / "models" / "gm_all.pt"))
    ap.add_argument("--out", default=str(ROOT / "gm_mpc_submission.zip"))
    args = ap.parse_args()
    with zipfile.ZipFile(args.out, "w", zipfile.ZIP_DEFLATED) as z:
        z.writestr("submission_policy.py", POLICY)
        for f in ["__init__.py", "features.py", "gm.py", "mpc.py"]:
            z.write(ROOT / "utils" / f, f"utils/{f}")
        z.write(args.model, "models/gm.pt")
        z.write(ROOT / "models" / "energy.json", "models/energy.json")
    print(f"wrote {args.out}")


if __name__ == "__main__":
    main()
