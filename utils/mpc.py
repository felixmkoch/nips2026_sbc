"""GM-MPC: zero-shot MPC through the frozen generalized zone model (GM).

Decision variables (re-planned every `replan` steps, move blocking of `block` steps):
  per zone : damper, reheat valve
  per AHU  : supply-air temperature setpoint, static pressure setpoint, recirculation
They enter the GM the way the simulator applies them:

    mixed air  = recirc * T_return + (1 - recirc) * T_out
    supply air = softmin(mixed air, setpoint)
    zone flow  = damper * fan * sqrt(p / 2000)

Cost over the horizon (mean over steps), optimized with Adam on sigmoid-parametrized inputs:

    0.6 * occ_k * mean_z s(T_zk; comfort band)              comfort, as in the reward
  + w_eco * (1 - occ_k) * mean_z s(T_zk; setback band)      outside occupancy
  + sum_z flow * (c_cool dT_coil + c_fan p + c_gas reheat dT_water) / n_AHU
  + w_du * (delta u)^2                                      smoothing

with s() the shortfall of the contest reward and c_* the fitted energy/carbon proxy
(models/energy.json, fit_energy.py). AHU on/off and the hot-water loop are rules.

Guardrail levels used in the paper are in LEVELS (the defaults are L1).
"""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import torch

from utils.features import FIDX, FUTURE, ZoneFeatureMap
from utils.gm import ZoneMLP

ROOT = Path(__file__).resolve().parents[1]
STEP_MIN = 5.0
FU = {n: i for i, n in enumerate(FUTURE)}
SAT_LO, SAT_HI = 285.0, 305.0      # supply-air setpoint range (K)
P_LO, P_HI = 200.0, 2000.0         # static pressure range (Pa)
REC_MAX = 0.7                      # simulator cap on recirculation
SAT_COOL_CMD = -0.7                # SAT command of an AHU that is off but would cool
HEAT_TOUT_K = 291.15               # hot-water loop runs below this outside temperature
assert FUTURE[:6] == ("damper", "reheat", "ahu_sat", "ahu_sp", "ahu_fan", "ahu_recirc")

LEVELS = {
    # MPC only: AHUs run during scheduled occupancy only, no warm-up, no setback band
    "L0": dict(preheat_h=0.0, unocc_band=(200.0, 400.0), w_eco=0.0),
    # + fixed 2 h warm-up, setback band from the metadata
    "L1": dict(),
    # + per-zone safety override, relaxed setback band (10-32 C)
    "L2": dict(safety_K=3.0, unocc_band=(283.15, 305.15)),
    # + optimal start, holiday detection
    "L3": dict(safety_K=3.0, unocc_band=(283.15, 305.15), optimal_start=True, holiday_detect=True),
}


def shortfall(T, lo, hi, w=5.0):
    d = torch.relu(lo - T) + torch.relu(T - hi)
    return torch.where(d <= w, d / w, 1.0 + ((d - w) / w) ** 2)


def softmin(a, b, tau=0.5):
    return -tau * torch.logsumexp(torch.stack([-a / tau, -b / tau]), dim=0)


def shift_blocks(z, steps, block):
    """Warm start: advance a block-parametrized plan [N, Hb, C] by `steps` and hold the last value."""
    u = z.repeat_interleave(block, dim=1)
    u = torch.cat([u[:, steps:], u[:, -1:].repeat(1, steps, 1)], dim=1)
    return u[:, ::block].contiguous()


def _logit(p):
    return float(np.log(p / (1 - p)))


class GMMPCPolicy:
    def __init__(self, building_meta_data, action_spec=None,
                 model_path=str(ROOT / "models" / "gm_all.pt"),
                 energy_path=str(ROOT / "models" / "energy.json"),
                 iters=8, lr=0.3, replan=2, block=3, w_eco=0.05, w_du=0.002, cool_scale=0.5,
                 preheat_h=2.0, unocc_band=None, safety_K=None, optimal_start=False,
                 holiday_detect=False, skip_idle=True, device="cpu"):
        torch.set_num_threads(1)
        m = self.meta = building_meta_data
        self.dev = torch.device(device)
        self.zm = ZoneFeatureMap(m)
        ck = torch.load(model_path, map_location=self.dev)
        self.model = ZoneMLP.from_args(ck["args"]).to(self.dev)
        self.model.load_state_dict(ck["state_dict"])
        self.model.eval().requires_grad_(False)
        self.L, self.H = ck["args"]["lookback"], ck["args"]["horizon"]
        c = torch.tensor(json.load(open(energy_path))["coef"][:3], dtype=torch.float32)
        c[1] *= cool_scale     # cooling term down-weighted (paper: x0.5)
        self.c_gas, self.c_cool, self.c_fan = c.tolist()

        self.iters, self.lr, self.replan, self.block = iters, lr, replan, block
        self.w_eco, self.w_du = w_eco, w_du
        self.preheat_h = 0.0 if optimal_start else preheat_h
        self.safety_K, self.optimal_start, self.holiday_detect = safety_K, optimal_start, holiday_detect
        self.skip_idle = skip_idle
        self.comfort = m["comfort_temp_window"]
        # outside occupancy the reward ignores comfort; the building may float inside this band
        self.eco = tuple(unocc_band) if unocc_band is not None else m["eco_temp_window"]
        self.h0, self.h1 = m["morning_start_hour"], m["evening_start_hour"]

        self.n_c, self.n_d = m["n_continuous_action"], m["n_discrete_action"]
        self.K = len(self.zm.ahu_ids)
        self.temp_idx = list(m["temp_indices"])[: self.K]
        press = list(m["pressure_indices"])
        self.pump_dp_idx = press[-1] if len(press) > self.K else None
        self.press_idx = press[: self.K]
        self.recirc_idx = list(m["recirculation_indices"])
        self.water_idx = list(m["water_indices"])
        f = m["observation_field_names"]
        self.i_hs, self.i_hc = f.index("hod_sin_000"), f.index("hod_cos_000")
        self.i_ds, self.i_dc = f.index("dow_sin_000"), f.index("dow_cos_000")
        self.zone_ahu_t = torch.tensor(self.zm.zone_ahu, device=self.dev)

        Hb = self.H // block
        self.z = torch.zeros(self.zm.V, Hb, 2, device=self.dev)       # zones: damper, reheat
        self.z[..., 0], self.z[..., 1] = -2.0, -3.0
        self.zp = torch.zeros(self.K, Hb, 3, device=self.dev)         # AHUs: sat, pressure, recirc
        self.zp[..., 0] = _logit((290.0 - SAT_LO) / (SAT_HI - SAT_LO))
        self.zp[..., 1] = _logit((1000.0 - P_LO) / (P_HI - P_LO))
        self.zp[..., 2] = _logit(0.95)
        self.plan = self.plant_plan = self.plant_q = None
        self.buf, self.t = [], 0
        self.ahu_on = np.zeros(self.K, dtype=bool)
        self.hws_on = True
        self.holiday, self.cur_day = False, None
        self.os_rate = {"heat": 2.0, "cool": 2.0}                       # learned warm-up rate (K/h)
        self.os_on, self.os_mode, self.os_t0, self.os_d0 = False, None, None, 0.0

    @property
    def name(self):
        return "gm_mpc"

    # ---------- clock and schedule ----------
    def _clock(self, obs):
        ah = np.arctan2(obs[self.i_hs], obs[self.i_hc]) % (2 * np.pi)
        ad = np.arctan2(obs[self.i_ds], obs[self.i_dc]) % (2 * np.pi)
        return ah, ad

    def _future_clock(self, ah, ad, ks):
        dh = 2 * np.pi * STEP_MIN / (24 * 60)
        return ah + dh * ks, ad + dh / 7 * ks

    @staticmethod
    def _hour_day(ah, ad):
        return (ah % (2 * np.pi)) / (2 * np.pi) * 24, np.floor((ad % (2 * np.pi)) / (2 * np.pi) * 7)

    def _schedule(self, ah, ad):
        """-> (occupied, comfort or warm-up window) for arrays of clock angles."""
        hour, day = self._hour_day(ah, ad)
        workday = day < 5
        if self.holiday and self.cur_day is not None:
            workday = workday & (day != self.cur_day)
        occ = workday & (hour >= self.h0) & (hour < self.h1)
        pre = workday & (hour >= self.h0 - self.preheat_h) & (hour < self.h1)
        return occ, pre

    def _comfort_mask(self, fah, occ):
        """Steps where comfort is costed: occupancy, plus the morning during an optimal start."""
        if not (self.optimal_start and self.os_on):
            return occ
        hour = (fah % (2 * np.pi)) / (2 * np.pi) * 24
        return occ | (hour < self.h0)

    def _idle(self, ah, ad):
        if self.ahu_on.any():
            return False
        fah, fad = self._future_clock(ah, ad, np.arange(1, self.H + 1))
        occ, pre = self._schedule(fah, fad)
        return not (pre.any() or self._comfort_mask(fah, occ).any())

    # ---------- guardrails ----------
    def _deficit(self, T):
        lo, hi = self.comfort
        heat = np.percentile(np.maximum(lo + 0.5 - T, 0.0), 75)
        cool = np.percentile(np.maximum(T - (hi - 0.5), 0.0), 75)
        return ("heat", heat) if heat >= cool else ("cool", cool)

    def _update_optimal_start(self, ah, ad, T):
        """Start the AHUs when deficit / learned rate reaches the time left until occupancy."""
        hour, day = self._hour_day(ah, ad)
        t_h = self.t * STEP_MIN / 60.0
        if day < 5 and self.h0 - 4.0 <= hour < self.h0:
            mode, d = self._deficit(T)
            if not self.os_on:
                lead = float(np.clip(d / self.os_rate[mode] + 0.25, 0.5, 4.0)) if d > 0 else 0.0
                if d > 0 and hour >= self.h0 - lead:
                    self.os_on, self.os_mode, self.os_t0, self.os_d0 = True, mode, t_h, d
        elif self.os_on and hour >= self.h0:
            elapsed = t_h - self.os_t0
            _, d1 = self._deficit(T)
            if elapsed > 0.25:
                achieved = max(self.os_d0 - d1, 0.0) / elapsed
                r = self.os_rate[self.os_mode]
                self.os_rate[self.os_mode] = float(np.clip(0.5 * r + 0.5 * max(achieved, 0.3), 0.3, 6.0))
            self.os_on = False

    def _update_holiday(self, ah, ad, n_occupants):
        """A workday on which nobody has arrived one hour after the start is treated as a holiday."""
        hour, day = self._hour_day(ah, ad)
        if day != self.cur_day:
            self.cur_day, self.holiday = day, False
        if n_occupants > 0:
            self.holiday = False
        elif day < 5 and self.h0 + 1.0 <= hour < self.h1:
            self.holiday = True

    # ---------- MPC ----------
    def _plant(self, zp):
        q = torch.sigmoid(zp).repeat_interleave(self.block, dim=1)           # [K, H, 3]
        return SAT_LO + (SAT_HI - SAT_LO) * q[..., 0], P_LO + (P_HI - P_LO) * q[..., 1], REC_MAX * q[..., 2], q

    def _optimize(self, x_now, obs):
        H, L, Tstd, Tmu = self.H, self.L, self.zm.T_std, self.zm.T_mean
        hist = self.buf[-L:]
        hist = [hist[0]] * (L - len(hist)) + hist
        past = torch.tensor(np.stack(hist, 1), dtype=torch.float32, device=self.dev)   # [V, L, F]

        ah, ad = self._clock(obs)
        fah, fad = self._future_clock(ah, ad, np.arange(1, H + 1))
        occ, pre = self._schedule(fah, fad)
        occ_cost = self._comfort_mask(fah, occ)
        pre = pre | (occ_cost & ~occ)
        fan_k = np.stack([(pre | self.ahu_on[k]).astype(np.float32) for k in range(self.K)])   # [K, H]

        # known / persisted future inputs; the first six columns are filled by the optimizer
        fut = np.repeat(x_now[:, None, :], H, axis=1)[..., [FIDX[n] for n in FUTURE]].copy()
        fut[..., FU["ahu_fan"]] = fan_k[self.zm.zone_ahu]
        fut[..., FU["hws_run"]] = np.where((fan_k.max(0) > 0) & self.hws_on, 1.0, -1.0)[None]
        if self.hws_on:   # a (re)started loop is assumed hot
            fut[..., FU["hws_T"]] = max(float(x_now[0, FIDX["hws_T"]]), 340.0)
        fut[..., FU["comfort_now"]] = occ.astype(np.float32)[None]
        fut[..., FU["hod_sin"]], fut[..., FU["hod_cos"]] = np.sin(fah)[None], np.cos(fah)[None]
        fut[..., FU["dow_sin"]], fut[..., FU["dow_cos"]] = np.sin(fad)[None], np.cos(fad)[None]
        fut = torch.tensor(fut, dtype=torch.float32, device=self.dev)
        fut_keep = fut[..., 6:]
        sat_off, sp_off, rec_off = fut[..., 2], torch.zeros_like(fut[..., 3]), fut[..., 5]

        occ_t = torch.tensor(occ_cost, dtype=torch.float32, device=self.dev)
        (lo_c, hi_c), (lo_e, hi_e) = self.comfort, self.eco
        T0 = past[:, -1, FIDX["T"]]
        T_ret = float((x_now[:, FIDX["T"]] * Tstd + Tmu).mean())
        T_out = fut[0, :, FU["T_out"]]
        hws, fan_z = fut[..., FU["hws_T"]], fut[..., FU["ahu_fan"]]
        on_z = fan_z > 0.5
        prev = None if self.plan is None else self.plan[:, self.replan - 1]
        prev_p = None if self.plant_q is None else self.plant_q[:, self.replan - 1]

        z = self.z.clone().requires_grad_(True)
        zp = self.zp.clone().requires_grad_(True)
        opt = torch.optim.Adam([z, zp], lr=self.lr)
        best = float("inf")
        for _ in range(self.iters):
            u = torch.sigmoid(z).repeat_interleave(self.block, dim=1)        # [V, H, 2]
            d01, r01 = 0.1 + 0.9 * u[..., 0], u[..., 1]                      # 10 % damper floor
            sat_sp, p_k, rec_k, q = self._plant(zp)
            mix_k = rec_k * T_ret + (1 - rec_k) * T_out[None]
            sat_k = softmin(mix_k, sat_sp)
            g = self.zone_ahu_t
            sat_z, p_z, mix_z, rec_z = sat_k[g], p_k[g], mix_k[g], rec_k[g]
            f = torch.cat([(2 * d01 - 1)[..., None], (2 * r01 - 1)[..., None],
                           torch.where(on_z, sat_z, sat_off)[..., None],
                           torch.where(on_z, p_z, sp_off)[..., None], fan_z[..., None],
                           torch.where(on_z, rec_z, rec_off)[..., None], fut_keep], dim=-1)
            T = (T0[:, None] + self.model(past, f)) * Tstd + Tmu               # [V, H] in K
            comfort = 0.6 * (shortfall(T, lo_c, hi_c).mean(0) * occ_t)
            eco = self.w_eco * (shortfall(T, lo_e, hi_e).mean(0) * (1 - occ_t))
            flow = d01 * fan_z * torch.sqrt(p_z / 2000.0)
            e = (flow * (self.c_cool * torch.relu(mix_z - sat_z) / 10.0 + self.c_fan * p_z / 1000.0
                         + self.c_gas * r01 * torch.relu(hws - sat_z) / 50.0)).sum(0) / self.K
            smooth = self.w_du * ((u[:, 1:] - u[:, :-1]) ** 2).mean() \
                + self.w_du * ((q[:, 1:] - q[:, :-1]) ** 2).mean()
            if prev is not None:
                smooth = smooth + self.w_du * ((u[:, 0] - prev) ** 2).mean()
            if prev_p is not None:
                smooth = smooth + self.w_du * ((q[:, 0] - prev_p) ** 2).mean()
            J = (comfort + eco + e).mean() + smooth
            opt.zero_grad(set_to_none=True)
            J.backward()
            opt.step()
            if J.item() < best:
                best = J.item()
                best_u, best_q = u.detach(), q.detach()
                best_phys = torch.stack([sat_sp, p_k, rec_k], dim=-1).detach()
        self.z = shift_blocks(z.detach(), self.replan, self.block)
        self.zp = shift_blocks(zp.detach(), self.replan, self.block)
        self.plan, self.plant_plan, self.plant_q = best_u, best_phys, best_q

    # ---------- policy ----------
    def get_action(self, obs):
        obs = np.asarray(obs, dtype=np.float32)
        x = self.zm.extract(obs)
        self.buf = (self.buf + [x])[-self.L:]
        ah, ad = self._clock(obs)
        if self.holiday_detect:
            self._update_holiday(ah, ad, float(x[0, FIDX["occ"]]))
        occ, pre = self._schedule(np.array([ah]), np.array([ad]))
        occ, pre = bool(occ[0]), bool(pre[0])
        T = x[:, FIDX["T"]] * self.zm.T_std + self.zm.T_mean
        if self.optimal_start:
            self._update_optimal_start(ah, ad, T)
            pre = pre or self.os_on

        # Layer 1: an AHU runs in the comfort / warm-up window or when a zone leaves the setback band
        lo_e, hi_e = self.eco
        for k in range(self.K):
            Tk = T[self.zm.zone_ahu == k]
            self.ahu_on[k] = pre or bool(Tk.size and (Tk.min() < lo_e + 0.5 or Tk.max() > hi_e - 0.5))
        any_on = bool(self.ahu_on.any())
        planned_reheat = self.plan is not None and bool((self.plan[..., 1] > 0.1).any())
        cold = float(x[0, FIDX["T_out"]]) < HEAT_TOUT_K or float(T.min()) < self.comfort[0] + 1.0
        self.hws_on = any_on and (cold or planned_reheat)

        if self.t % self.replan == 0 or self.plan is None:
            if self.skip_idle and self.plan is not None and self._idle(ah, ad):
                self.plan = torch.zeros_like(self.plan)        # no airflow: dampers at minimum, no reheat
            else:
                self._optimize(x, obs)
        step = self.t % self.replan
        u = self.plan[:, step].cpu().numpy()
        d01, r01 = 0.1 + 0.9 * u[:, 0], u[:, 1]
        self.t += 1

        if self.safety_K is not None:   # zones far outside the active band get a fixed override
            lo, hi = self.comfort if (occ or pre) else self.eco
            cold_z, hot_z = T < lo - self.safety_K, T > hi + self.safety_K
            r01 = np.where(cold_z, 1.0, np.where(hot_z, 0.0, r01))
            d01 = np.where(cold_z | hot_z, np.clip(np.maximum(lo - T, T - hi) / 2.0, 0.3, 1.0), d01)

        cont = np.zeros(self.n_c, dtype=np.float32)
        disc = np.zeros(self.n_d, dtype=np.int32)
        cont[self.zm.damper_act] = 2 * d01 - 1
        cont[self.zm.reheat_act] = 2 * r01 - 1
        cont[self.recirc_idx] = 1.0
        hi_band = self.comfort[1] if occ else self.eco[1]
        for k in range(self.K):
            disc[k] = int(self.ahu_on[k])
            if self.ahu_on[k]:
                sat, p, rec = self.plant_plan[k, step].tolist()
                cont[self.temp_idx[k]] = 2 * (sat - SAT_LO) / (SAT_HI - SAT_LO) - 1
                cont[self.press_idx[k]] = 2 * p / 2000.0 - 1
                if k < len(self.recirc_idx):
                    cont[self.recirc_idx[k]] = 2 * rec - 1
            else:
                Tk = T[self.zm.zone_ahu == k]
                cont[self.temp_idx[k]] = SAT_COOL_CMD if (Tk.size and Tk.max() > hi_band - 0.5) else 1.0
                cont[self.press_idx[k]] = -1.0
        heat = self.hws_on and bool((r01 > 0.05).any())
        cont[self.water_idx] = 1.0 if heat else -1.0       # 350 K supply while heating
        if self.pump_dp_idx is not None:
            cont[self.pump_dp_idx] = 1.0 if self.hws_on else -1.0
        disc[self.n_d - 1] = int(self.hws_on)
        return {"continuous_action": cont, "discrete_action": disc}
