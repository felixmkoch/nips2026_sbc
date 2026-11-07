"""Thin helpers around the competition starter kit (simulator, scenarios, weather)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
KIT = Path(os.environ.get("SB_KIT", ROOT / "starter-kit")).resolve()
WEATHER = KIT / "smart_buildings" / "weather"
STEPS = 8640                                   # 30 days of 5-min steps
FOLDS = ["atlanta", "denver", "fairbanks", "phoenix", "singapore"]
STATIONS = FOLDS + ["minneapolis"]


def enter_kit():
    """The kit resolves its data relative to its own folder."""
    os.chdir(KIT)
    if str(KIT) not in sys.path:
        sys.path.insert(0, str(KIT))


def station(scenario: str) -> str:
    return scenario.split("/")[1].rsplit("_", 1)[0]


def scenarios(stations=None) -> list[str]:
    """The 30 development scenarios ("building_train_1/fairbanks_1", ...)."""
    ts = yaml.safe_load(open(KIT / "smart_buildings" / "training_set.yaml"))["scenarios"]
    out = [f"{s['building']}/{s['weather']}" for s in ts]
    return [s for s in out if stations is None or station(s) in stations]


def shifted_csv(name: str, offset: int) -> str:
    """Station weather shifted by `offset` K, written next to the originals (kit-relative path)."""
    if offset == 0:
        return f"csv/{name}.csv"
    fn = f"{name}_{'p' if offset > 0 else 'm'}{abs(offset)}.csv"
    if not (WEATHER / "csv" / fn).exists():
        df = pd.read_csv(WEATHER / "csv" / f"{name}.csv")
        df["TempC"] = df["TempC"] + offset
        if "TempF" in df:
            df["TempF"] = df["TempC"] * 9 / 5 + 32
        df.to_csv(WEATHER / "csv" / fn, index=False)
    return f"csv/{fn}"


def make_env(building_yaml, weather: dict, work_dir):
    """Simulator for a building config + weather config. Returns (env, meta, n_cont, n_disc)."""
    enter_kit()
    from smart_buildings.evaluate import create_building_meta_data, load_hybrid_environment
    from smart_buildings.smart_control.utils.scenario_generator import (
        generate_scenario_from_config, load_scenario_from_parts)

    work_dir = Path(work_dir).resolve()
    work_dir.mkdir(parents=True, exist_ok=True)
    wy = work_dir / f"{weather['name']}.yaml"
    yaml.safe_dump(weather, open(wy, "w"), sort_keys=False)
    cfg = load_scenario_from_parts(str(building_yaml), str(wy), output_base_dir=str(work_dir))
    out = Path(generate_scenario_from_config(cfg)["output_dir"])
    gin = out / "config.gin"
    gin.write_text(gin.read_text().replace("\\", "/"))       # Windows paths break gin
    env = load_hybrid_environment(gin)
    env._occupancy_normalization_constant = 125.0
    env.metrics_path = None
    meta = create_building_meta_data(env, out)
    spec = env.action_spec()
    return env, meta, spec["continuous_action"].shape[0], spec["discrete_action"].shape[0]


def plant_indices(meta) -> list[int]:
    """Continuous actions of the plant (AHU setpoints, recirculation, hot water)."""
    K = len(meta["ahu_zone_assignments"])
    return sorted(set(list(meta["temp_indices"])[:K] + list(meta["pressure_indices"])
                      + list(meta["recirculation_indices"]) + list(meta["water_indices"])))
