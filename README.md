# Multi-UAV Delivery with Evolutionary Policy Optimization

A 3D research simulator for decentralized urban delivery. Each UAV flies from a rooftop station to a delivery waypoint, returns to its assigned pad, and lands. A mission counts as complete after the return landing. UAVs act on local observations while sharing airspace and rooftop pads.

![Top-down view of 12 UAV routes through a 5 km Vancouver crop](docs/figures/vancouver-fleet-routes.png)

*Vancouver fleet replay on a 5 km-wide crop. Redrawn from the replay in thesis Figure 5.11.*

## Simulator and policies

The simulator builds city crops from Overture Maps building footprints and heights. It models rooftops, small obstacles, and wires where the map data supports them. Optional settings add wind, sensing noise, command delay, birds, and pedestrians. The built-in synthetic city lets you run checks without downloading maps.

- **PPO** uses one shared policy.
- **Latent PPO** conditions the shared actor and critic on fixed latent vectors.
- **UAV EPO** evolves follower latents and reward preferences for urgency, risk sensitivity, and speed. An action-diversity loss encourages different responses to the same observations. Fleet tests check near-pad collisions and throughput before promoting a follower.
- **Paper EPO** is a separate UAV implementation of Wang et al.’s algorithm. Its master learns from its own rollouts and importance-weighted follower transitions. [EPO paper](https://arxiv.org/abs/2503.19037)

![Shared UAV EPO actor and critic with latent conditioning](docs/figures/latent-actor-critic.png)

*FiLM conditioning in the shared actor and critic. Thesis Figure 4.2.*

## Main results

The reviewed thesis compared PPO, latent PPO, and UAV EPO on 324 mission records per method across Barcelona, Helsinki, and Vancouver. Each method used seeds 14, 23, and 1000, with 108 missions per seed.

| Method | Final checkpoint at 800 iterations | Validation-selected checkpoint |
| --- | ---: | ---: |
| PPO | 280/324 (86.42%) | 274/324 (84.57%) |
| Latent PPO | **285/324 (87.96%)** | **290/324 (89.51%)** |
| UAV EPO | 273/324 (84.26%) | 281/324 (86.73%) |

Latent PPO led under both checkpoint rules. EPO completed seven fewer missions than PPO at iteration 800 and seven more with validation-selected checkpoints. These are the archived thesis results from Tables 5.2 and 5.6. The current rerun protocol is described below.

In a **separate long-route pilot**, one EPO checkpoint completed 12 of 13 solo missions and 140 of 156 missions in 12-UAV fleets. The longest successful route had a direct delivery-and-return distance of **7.98 km**, compared with a 700 m training cap. The pilot used 13 selected starting configurations. See thesis §5.6.2 and Table 5.11.

## Quick start

Run from the repository root with [uv](https://docs.astral.sh/uv/getting-started/installation/). The lock targets Python 3.11 on 64-bit Windows and Linux.

```sh
uv sync --locked
uv run --locked -m src.uav_epo.cli --mode selftest
uv run --locked -m src.uav_epo.cli --mode smoke --maps synthetic
uv run --locked -m src.uav_epo.cli --mode train --variant epo --maps synthetic --iters 10 --seed 23
```

For city runs, export map data into `geojson_maps/` or supply explicit map paths. The exporter documents city selection and available layers in its help.

```sh
uv run --locked -m scripts.map_load --help
```

- **Training:** New York, Amsterdam, Boston, Chicago, Las Vegas, Seattle.
- **Validation:** Philadelphia, San Francisco, Berlin.
- **Held-out test:** Vancouver, Helsinki, Barcelona.

## Run a paired ablation

```sh
uv run --locked -m src.uav_epo.cli --mode ablation --seeds "14,23,1000" --iters 800 --episodes 108
```

The current runner trains all three variants for each seed and evaluates their final masters on the same held-out fleet scenarios. It scores each initial UAV mission once. Finished UAVs retire from traffic, and the crop stays fixed. The evaluator rounds the requested mission count up to complete fleets and covers each selected map.

- `logs/ablation_manifest.csv` records the mission IDs, crop and noise seeds, and start, delivery, and return coordinates.
- `logs/ablation_missions.csv` records mission outcomes by method and training seed.
- `logs/ablation.csv` reports one summary row per method and seed. `logs/ablation_paired.csv` reports within-seed differences in counts and percentage points.

The separate `benchmark` mode compares learned policies with classical planners such as A*, RRT, and ORCA. Run `uv run --locked -m src.uav_epo.cli --help` for map overrides, checkpoint selection, and visualization options. Paper EPO has its own entry point, `uv run --locked -m src.uav_epo.training.epo --help`, and its own checkpoint format.

This is a simulation study. Its results describe performance under the modeled maps, traffic, and flight dynamics.
