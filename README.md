# Multi-UAV Delivery with Evolutionary Policy Optimization

A 3D simulator for decentralized drone delivery in urban airspace. Each UAV uses local observations to fly to a delivery waypoint, return to its rooftop pad, and land. The project includes PPO baselines, a UAV adaptation of Evolutionary Policy Optimization (EPO), and tools for training, benchmarking, and replaying missions.

## Quick start

Run from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/). The lock targets Python 3.11 on 64-bit Windows and Linux. The synthetic city needs no map downloads.

```sh
uv sync --locked
uv run --locked -m src.uav_epo.cli --mode selftest
uv run --locked -m src.uav_epo.cli --mode smoke --maps synthetic
uv run --locked -m src.uav_epo.cli --mode train --variant epo --maps synthetic --iters 10 --seed 23
```

## Simulator and methods

The simulator builds city crops from Overture Maps building footprints and heights. It models rooftops, small obstacles, and wires where the map data supports them. Optional settings add wind, sensing noise, command delay, birds, and pedestrians.

- **PPO** uses one shared policy.
- **Latent PPO** conditions the shared actor and critic on fixed latent vectors.
- **UAV EPO** co-evolves follower embeddings and reward preferences for urgency, risk sensitivity, and speed. An action-diversity loss encourages different responses to the same observations. Fleet tests use near-pad collisions and throughput to screen promotion candidates.
- **Paper EPO** is a separate UAV implementation of Wang et al.’s algorithm. Its master learns from its own rollouts and importance-weighted follower transitions. [EPO paper](https://arxiv.org/abs/2503.19037)

![Shared UAV EPO actor and critic with latent conditioning](docs/figures/latent-actor-critic.png)

*FiLM conditioning in the shared actor and critic. Thesis Figure 4.2.*

## Results

These results come from Chapter 5 of the reviewed thesis. The experiments use different traffic and scoring protocols.

### Masked mixed-fleet test

**EPO led with 23/27 landings (85.2%)**, compared with **21/27 (77.8%)** for latent PPO and **20/27 (74.1%)** for PPO. EPO also landed **23/27** with full observations.

The test masked the focal UAV’s direct neighbor inputs. Its navigation and pad-availability inputs remained available, and 11 independently trained PPO and latent PPO UAVs supplied background traffic. Each method scored **one focal UAV per scenario** under each observation condition, giving **3 training seeds × 9 scenarios × 1 UAV = 27 missions**. See *Sensitivity to Observation Masking* in the thesis.

### Standard held-out ablation

The ablation used seeds **14, 23, and 1000** across Barcelona, Helsinki, and Vancouver. Each method controlled and scored the **entire 12-UAV fleet**, giving **3 training seeds × 9 scenarios × 12 UAVs = 324 missions per method**.

| Method | Final checkpoint at 800 iterations | Validation-selected checkpoint |
| --- | ---: | ---: |
| PPO | 280/324 (86.42%) | 274/324 (84.57%) |
| Latent PPO | **285/324 (87.96%)** | **290/324 (89.51%)** |
| UAV EPO | 273/324 (84.26%) | 281/324 (86.73%) |

Latent PPO led under both checkpoint rules. EPO completed seven fewer missions than PPO at iteration 800 and seven more under validation-based checkpoint selection. See thesis Tables 5.2 and 5.6.

### Long-range pilot

One EPO checkpoint completed **140/156 fleet missions** with 12 UAVs and **12/13 solo missions** without retraining. The longest successful mission had a **7.98 km direct round-trip distance**. Training used a **700 m mission cap**. The pilot covered 13 selected starting configurations. See thesis §5.6.2 and Table 5.11.

![Top-down view of 12 UAV routes through a 5 km Vancouver crop](docs/figures/vancouver-fleet-routes.png)

*Vancouver fleet replay on a 5 km crop. Redrawn from the replay in thesis Figure 5.11.*

## City maps and experiments

Export city data into `geojson_maps/` or supply explicit paths with `--maps`, `--eval-maps`, and `--test-maps`.

```sh
uv run --locked -m scripts.map_load --help
```

- **Training:** New York, Amsterdam, Boston, Chicago, Las Vegas, Seattle.
- **Validation:** Philadelphia, San Francisco, Berlin.
- **Held-out test:** Vancouver, Helsinki, Barcelona.

Run the current paired ablation after preparing the maps:

```sh
uv run --locked -m src.uav_epo.cli --mode ablation --seeds "14,23,1000" --iters 800 --episodes 108
```

The current runner evaluates final checkpoints on the same initial fleets and retires each UAV when its mission ends. It rounds the mission budget up to complete fleets and covers every selected map. The thesis figures above are archived results from the earlier evaluation.

- `logs/ablation_manifest.csv` records scenario seeds and mission coordinates.
- `logs/ablation_missions.csv` records individual outcomes.
- `logs/ablation.csv` reports a summary per method and seed. `logs/ablation_paired.csv` reports within-seed differences.

The CLI also supports classical planner benchmarks, checkpoint evaluation, and figure generation. Use `uv run --locked -m src.uav_epo.cli --help` for options. Use `uv run --locked -m src.uav_epo.training.epo --help` for the standalone paper EPO trainer and its separate checkpoint format.

## Repository layout

- [scripts/](scripts/) · Command-line wrappers and map export.
- [src/uav_epo/envs/](src/uav_epo/envs/) and [src/uav_epo/maps/](src/uav_epo/maps/) · Simulator and city geometry.
- [src/uav_epo/training/](src/uav_epo/training/) · PPO, UAV EPO, and paper EPO.
- [src/uav_epo/experiments/](src/uav_epo/experiments/) and [src/uav_epo/evaluation/](src/uav_epo/evaluation/) · Ablations and benchmarks.
- [src/uav_epo/visualization/](src/uav_epo/visualization/) · Plots and fleet replays.

The reported results describe simulated missions under the tested map, traffic, and flight settings.
