"""Pretrain the generalized zone model (GM) on the excitation data.

Every zone of every source building is one sample stream; batches are random
(zone, time) windows of lookback L and horizon H. The target is the zone
temperature change relative to the last measurement.

Splits (sources sorted by name, grouped by station):
  --holdout <station>  leave-one-station-out: 5 buildings of each remaining station
                       (incl. minneapolis) for training, the 6th building of the first
                       remaining station with one for validation
  --holdout none       all buildings except building_0748 (validation) -> gm_all.pt

Usage: python train.py --holdout fairbanks --out models/gm_loso_fairbanks.pt
"""

from __future__ import annotations

import argparse
import glob
import pickle
import time
from pathlib import Path

import numpy as np
import torch

from utils.features import FIDX, FUTURE_IDX, ZoneFeatureMap
from utils.gm import ZoneMLP
from utils.kit import STATIONS

ROOT = Path(__file__).resolve().parent


def split(data_dir, holdout):
    files = sorted(glob.glob(str(Path(data_dir) / "*.npz")))
    if holdout == "none":
        val = [f for f in files if "building_0748" in f]
        return [f for f in files if f not in val], val
    by = {s: [f for f in files if Path(f).name.split("__")[1].startswith(s + "_")] for s in STATIONS}
    rest = [s for s in STATIONS if s != holdout]
    train = [f for s in rest for f in by[s][:5]]
    val = next(by[s][5:6] for s in rest if len(by[s]) > 5)
    return train, val


class Streams:
    """Zone streams concatenated in time (float16 on the CPU or GPU) with start/length per stream."""

    def __init__(self, files, max_zones=None, seed=0):
        rng = np.random.default_rng(seed)
        chunks, starts, lens, pos = [], [], [], 0
        for f in files:
            meta = pickle.load(open(f.replace(".npz", ".meta.pkl"), "rb"))
            x = ZoneFeatureMap(meta).extract(np.load(f)["obs"])        # [T, V, F]
            zs = np.arange(x.shape[1])
            if max_zones is not None and len(zs) > max_zones:
                zs = np.sort(rng.choice(zs, max_zones, replace=False))
            for z in zs:
                chunks.append(x[:, z].astype(np.float16))
                starts.append(pos)
                lens.append(x.shape[0])
                pos += x.shape[0]
        self.X = np.concatenate(chunks)
        self.start, self.len = np.array(starts), np.array(lens)

    def to(self, dev):
        self.X = torch.tensor(self.X, device=dev)
        self.start = torch.tensor(self.start, device=dev)
        self.len = torch.tensor(self.len, device=dev)
        return self

    def sample(self, B, L, H, gen):
        w = (self.len - L - H - 1).clamp(min=1).float()
        n = torch.multinomial(w, B, replacement=True, generator=gen)
        u = torch.rand(B, device=self.X.device, generator=gen)
        return n, (L - 1 + u * (self.len[n] - L - H - 1).float()).long()

    def batch(self, n, t, L, H, dev):
        base = (self.start[n] + t)[:, None]
        past = self.X[base + torch.arange(-L + 1, 1, device=self.X.device)].to(dev, torch.float32)
        fut = self.X[base + torch.arange(1, H + 1, device=self.X.device)].to(dev, torch.float32)
        return past, fut[..., FUTURE_IDX], fut[..., FIDX["T"]] - past[:, -1:, FIDX["T"]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default=str(ROOT / "data" / "excitation"))
    ap.add_argument("--holdout", default="none", choices=STATIONS[:5] + ["none"])
    ap.add_argument("--out", default=str(ROOT / "models" / "gm_all.pt"))
    ap.add_argument("--lookback", type=int, default=12)
    ap.add_argument("--horizon", type=int, default=12)
    ap.add_argument("--hidden", type=int, default=256)
    ap.add_argument("--layers", type=int, default=3)
    ap.add_argument("--batch", type=int, default=4096)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--iters", type=int, default=2000, help="batches per epoch")
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--max-zones", type=int, default=32, help="zones sampled per building (memory cap)")
    ap.add_argument("--store", default="gpu", choices=["gpu", "cpu"])
    args = ap.parse_args()

    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    tr_f, va_f = split(args.data, args.holdout)
    print(f"{len(tr_f)} train / {len(va_f)} val buildings ({Path(va_f[0]).name}), device={dev}")
    Xtr, Xva = Streams(tr_f, args.max_zones), Streams(va_f, args.max_zones, seed=1)

    margs = dict(lookback=args.lookback, horizon=args.horizon, hidden=args.hidden, layers=args.layers,
                 time_once=True)
    model = ZoneMLP.from_args(margs).to(dev)
    sub = Xtr.X[np.random.default_rng(0).choice(len(Xtr.X), min(len(Xtr.X), 2_000_000), replace=False)]
    model.mu.copy_(torch.tensor(sub.astype(np.float32).mean(0)))
    model.sd.copy_(torch.tensor(np.maximum(sub.astype(np.float32).std(0), 1e-3)))
    sdev = dev if args.store == "gpu" else torch.device("cpu")
    Xtr, Xva = Xtr.to(sdev), Xva.to(sdev)

    opt = torch.optim.Adam(model.parameters(), lr=args.lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, args.epochs)
    gen = torch.Generator(device=sdev).manual_seed(0)
    vgen = torch.Generator(device=sdev).manual_seed(1)
    L, H = args.lookback, args.horizon
    vbatches = [Xva.sample(args.batch, L, H, vgen) for _ in range(20)]
    best = float("inf")
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for ep in range(args.epochs):
        t0, tl = time.time(), 0.0
        model.train()
        for _ in range(args.iters):
            past, fut, dT = Xtr.batch(*Xtr.sample(args.batch, L, H, gen), L, H, dev)
            loss = torch.mean((model(past, fut) - dT) ** 2)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tl += loss.item()
        sched.step()
        model.eval()
        with torch.no_grad():
            err = torch.cat([(model(p, f) - d).abs() for p, f, d in
                             (Xva.batch(n, t, L, H, dev) for n, t in vbatches)]) * 5.0      # K
        flag = ""
        if err.mean().item() < best:
            best = err.mean().item()
            torch.save({"state_dict": model.state_dict(), "args": margs}, args.out)
            flag = " *"
        print(f"ep {ep:02d} train_mse={tl / args.iters:.5f} val_MAE={err.mean():.3f}K "
              f"(1h {err[:, -1].mean():.3f}K) {time.time() - t0:.0f}s{flag}", flush=True)


if __name__ == "__main__":
    main()
