## GM-MPC for the Smart Buildings Challenge

Code for the paper *"Data-Efficient Control for Office Buildings with Generalized Model-based MPC"*, which is part of the NeurIPS 2026 Smart Buildings Competition track.

The repository contains the pretrained models, the controller with the four guardrail levels L0-L3, and the scripts to reproduce the development results. The data and training scripts are included for completeness; the pretrained weights are enough to reproduce all controller results.

## Setup

Python >= 3.12. The simulator and the 30 development scenarios come from the official starter kit, which `setup.sh` clones into `./starter-kit` (pinned commit) and installs:

```
conda create -n gm_mpc python=3.12
conda activate gm_mpc
bash setup.sh
```

On Windows without bash, run the four commands in `setup.sh` by hand. To use an existing checkout of the kit, set `SB_KIT=/path/to/starter-kit`.

## Reproduce the results

Development results (leave-one-station-out: each scenario is controlled with the GM that never saw its station):

```
python evaluate.py --policy L0 L1 L2 L3 --workers 8
python evaluate.py --policy pid pid_water --workers 8       # optional, otherwise taken from the kit
python report.py                                            # Table 1, fig_scores.pdf
python plot_trajectories.py                                 # Figure 2
python plot_excitation.py                                   # Figure 1
```

One GM-MPC run (30 days, 8640 steps) takes 10-25 min on one CPU core; all 120 runs take a few hours with 8 workers. Outputs go to `results/`. Expected overall scores (mean regret per step, lower is better):

| PID-W | L0 | L1 | L2 | L3 |
|---|---|---|---|---|
| 0.0541 | 0.0241 | 0.0170 | 0.0155 | 0.0130 |

Blind test: `python kaggle_package.py` packages the controller with `models/gm_all.pt` (pretrained on all six stations) for the Kaggle inference server.

## Pretraining (optional)

```
# 33 source buildings x 1 year, ~2.4 GB
python generate_data.py --workers 8
python train.py --holdout fairbanks --out models/gm_loso_fairbanks.pt
python train.py --holdout none --out models/gm_all.pt
# energy/carbon proxy
python fit_energy.py                                    
```

`data/buildings/` holds the 33 source building configs, drawn with the kit's building generator inside the size envelope of the six development buildings. `data/sources.csv` assigns each building its weather station, temperature offset, convection coefficient and random seed. Training takes a few minutes per model on one GPU, most of it loading the data. The shipped `energy.json` was fitted on an earlier set of 30-day excitation episodes, so `fit_energy.py` on the new data gives slightly different coefficients.

## Guardrail levels

| | AHU schedule | setback band | safety override | optimal start, holidays |
|---|---|---|---|---|
| L0 | occupancy only | none | - | - |
| L1 | + 2 h warm-up | metadata (eco band) | - | - |
| L2 | + 2 h warm-up | 10-32 C | 3 K | - |
| L3 | learned start | 10-32 C | 3 K | yes |

All levels share the same GM and MPC settings: 1 h horizon, 15 min move blocking, re-planning every 10 min, 8 Adam steps (lr 0.3), cooling term of the energy proxy x0.5.

## Citation
Please cite us with
```
@inproceedings{
  koch2026dataefficient,
  title={Data-Efficient Control for Office Buildings with Generalized Model-based {MPC}},
  author={Felix Koch and Fabian Raisch and Benjamin Sch{\"a}fer and Benjamin Tischler},
  booktitle={The Smart Buildings Challenge [Neurips 2026 Competition]},
  year={2026},
  url={https://openreview.net/forum?id=xnZYhk5UUx}
}
```
