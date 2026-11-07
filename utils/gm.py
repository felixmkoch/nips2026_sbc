"""Generalized zone model: one MLP shared by every zone of every building.

Input: lookback window of zone features plus the known/planned future inputs
(damper and reheat trajectories, plant setpoints, weather persistence, time).
Output: zone temperature change over the horizon, relative to the last
observed temperature, in normalized observation units (1 unit = T_std K).
"""

from __future__ import annotations

import torch
import torch.nn as nn

from utils.features import FEATURES, FUTURE, F, FUTURE_IDX

# Deterministic given the current time (and, for the past comfort flags, already
# summarized by the current ones); with time_once=True they enter only once.
CLOCK = ("hod_sin", "hod_cos", "dow_sin", "dow_cos")
PAST_ONCE = [FEATURES.index(n) for n in CLOCK + ("comfort_now", "comfort_soon")]
PAST_EVERY = [i for i in range(F) if i not in PAST_ONCE]
FUT_EVERY = [i for i, n in enumerate(FUTURE) if n not in CLOCK]


class ZoneMLP(nn.Module):
    def __init__(self, lookback: int = 12, horizon: int = 24, hidden: int = 256, layers: int = 3,
                 time_once: bool = False):
        super().__init__()
        self.lookback, self.horizon, self.time_once = lookback, horizon, time_once
        if time_once:
            n_in = lookback * len(PAST_EVERY) + len(PAST_ONCE) + horizon * len(FUT_EVERY)
        else:
            n_in = lookback * F + horizon * len(FUTURE_IDX)
        dims = [n_in] + [hidden] * layers
        mods = []
        for a, b in zip(dims[:-1], dims[1:]):
            mods += [nn.Linear(a, b), nn.ReLU()]
        mods.append(nn.Linear(hidden, horizon))
        self.net = nn.Sequential(*mods)
        # feature scaler (fitted on source data), stored with the weights
        self.register_buffer("mu", torch.zeros(F))
        self.register_buffer("sd", torch.ones(F))

    def forward(self, past: torch.Tensor, future: torch.Tensor) -> torch.Tensor:
        """past [B, L, F], future [B, H, len(FUTURE)] in raw obs scale -> dT [B, H]."""
        p = (past - self.mu) / self.sd
        f = (future - self.mu[FUTURE_IDX]) / self.sd[FUTURE_IDX]
        if self.time_once:
            x = torch.cat([p[:, :, PAST_EVERY].flatten(1), p[:, -1, PAST_ONCE],
                           f[:, :, FUT_EVERY].flatten(1)], dim=1)
        else:
            x = torch.cat([p.flatten(1), f.flatten(1)], dim=1)
        return self.net(x)

    @classmethod
    def from_args(cls, a: dict) -> "ZoneMLP":
        return cls(a["lookback"], a["horizon"], a["hidden"], a["layers"], a.get("time_once", False))
