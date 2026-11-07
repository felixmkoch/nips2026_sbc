"""Per-zone feature extraction shared by training and the MPC policy.

A building's flat observation vector is mapped to a [V zones, F features] array
using only building_meta_data, so the same code runs offline on logged data and
online inside the policy. Every zone of every building becomes one sample
stream for the shared ("generalized") zone model.
"""

from __future__ import annotations

import re

import numpy as np

# Lookback features, per zone and step.
FEATURES = (
    "T",            # zone air temperature
    "damper",       # damper position actually applied (after the 10 % floor)
    "reheat",       # reheat valve position actually applied
    "flow_sp",      # zone airflow setpoint
    "T_group",      # mean temperature of the zones on the same AHU
    "ahu_sat",      # AHU supply air temperature (sensor)
    "ahu_sp",       # AHU static pressure (sensor)
    "ahu_fan",      # AHU supply fan run command
    "ahu_recirc",   # AHU recirculation
    "ahu_flow",     # AHU supply air flow (sensor)
    "hws_T",        # hot water supply temperature (sensor)
    "hws_run",      # hot water system run status
    "T_out",        # outside air temperature
    "occ",          # building occupant count
    "comfort_now",
    "comfort_soon",
    "hod_sin", "hod_cos", "dow_sin", "dow_cos",
)
F = len(FEATURES)
FIDX = {n: i for i, n in enumerate(FEATURES)}

# Inputs known (or planned) over the prediction horizon. damper/reheat are the
# MPC decision variables; plant values come from Layer 1 / persistence; time and
# schedule are known exactly.
FUTURE = ("damper", "reheat", "ahu_sat", "ahu_sp", "ahu_fan", "ahu_recirc",
          "hws_T", "hws_run", "T_out", "comfort_now",
          "hod_sin", "hod_cos", "dow_sin", "dow_cos")
FUTURE_IDX = [FIDX[n] for n in FUTURE]
DECISION_POS = [FUTURE.index("damper"), FUTURE.index("reheat")]


def _num(s: str) -> int:
    m = re.search(r"(\d+)", s)
    return int(m.group(1)) if m else 0


class ZoneFeatureMap:
    """Index tables from building_meta_data into the flat observation."""

    def __init__(self, meta: dict):
        names = list(meta["observation_field_names"])
        pos = {n: i for i, n in enumerate(names)}

        zone_ids = sorted({n.split("_zone_air_temperature_sensor")[0]
                           for n in names if n.endswith("_zone_air_temperature_sensor")},
                          key=_num)
        vav_to_ahu = {}
        for ahu, rooms in meta["ahu_zone_assignments"].items():
            for r in rooms:
                vav_to_ahu[r.replace("room_", "VAV_")] = ahu
        self.zone_ids = [z for z in zone_ids if z in vav_to_ahu]
        self.ahu_ids = sorted(meta["ahu_zone_assignments"], key=_num)
        self.V = len(self.zone_ids)

        def zf(z, f):
            return pos[f"{z}_{f}"]

        def af(a, f):
            return pos[f"ahs_{a}_{f}"]

        Z = self.zone_ids
        A = [vav_to_ahu[z] for z in Z]
        self.zone_ahu = np.array([self.ahu_ids.index(a) for a in A])
        cols = {
            "T": [zf(z, "zone_air_temperature_sensor") for z in Z],
            "damper": [zf(z, "supply_air_damper_percentage_command") for z in Z],
            "reheat": [zf(z, "reheat_valve_percentage_command") for z in Z],
            "flow_sp": [zf(z, "supply_air_flowrate_setpoint") for z in Z],
            "ahu_sat": [af(a, "supply_air_temperature_sensor") for a in A],
            "ahu_sp": [af(a, "supply_air_static_pressure_sensor") for a in A],
            "ahu_fan": [af(a, "supply_fan_run_command") for a in A],
            "ahu_recirc": [af(a, "recirculation_percentage_command") for a in A],
            "ahu_flow": [af(a, "supply_air_flowrate_sensor") for a in A],
            "hws_T": [pos["hws_supply_water_temperature_sensor"]] * self.V,
            "hws_run": [pos["hws_run_status"]] * self.V,
            "T_out": [af(self.ahu_ids[0], "outside_air_temperature_sensor")] * self.V,
            "occ": [pos["num_occupants"]] * self.V,
            "comfort_now": [pos["comfort_mode_now"]] * self.V,
            "comfort_soon": [pos["comfort_mode_soon"]] * self.V,
            "hod_sin": [pos["hod_sin_000"]] * self.V,
            "hod_cos": [pos["hod_cos_000"]] * self.V,
            "dow_sin": [pos["dow_sin_000"]] * self.V,
            "dow_cos": [pos["dow_cos_000"]] * self.V,
        }
        # [F, V] gather table; T_group is filled in separately
        self.gather = np.zeros((F, self.V), dtype=np.int64)
        for name, idx in cols.items():
            self.gather[FIDX[name]] = idx
        self.group_masks = np.stack([self.zone_ahu == k for k in range(len(self.ahu_ids))])

        # action indices (normalized [-1, 1] continuous vector)
        zai = meta["zone_action_indices"]
        self.damper_act = np.array([zai[z]["supply_air_damper_percentage_command"] for z in Z])
        self.reheat_act = np.array([zai[z]["reheat_valve_percentage_command"] for z in Z])

        on = meta["observation_normalization_metadata"]["zone_air_temperature_sensor"]
        self.T_mean, self.T_std = on["sample_mean"], on["sample_std"]

    def extract(self, obs: np.ndarray) -> np.ndarray:
        """obs [..., n_obs] -> features [..., V, F] (raw observation scale)."""
        x = obs[..., self.gather]                 # [..., F, V]
        x = np.moveaxis(x, -2, -1).copy()          # [..., V, F]
        T = x[..., FIDX["T"]]
        grp = np.zeros_like(T)
        for m in self.group_masks:
            if m.any():
                grp[..., m] = T[..., m].mean(axis=-1, keepdims=True)
        x[..., FIDX["T_group"]] = grp
        return x
