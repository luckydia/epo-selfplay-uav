"""Synthetic regression checks for training."""


from pathlib import Path
import math
import os
import random
import tempfile

import numpy as np
import torch

from src.uav_epo import config
from src.uav_epo.agents.policy import LatentActorCritic
from src.uav_epo.config import (
    ACTION_DIM,
    CURR_END_DIST,
    CURR_START_DIST,
    DEVICE,
    EVAL_CROPS,
    EVAL_EVERY,
    GATE_INTERVAL,
    GATE_STEP,
    LATENT_DIM,
    MASTER_PROB,
    MAX_HAZARD_STAGE,
    MIN_EPISODES_PER_LATENT,
    MIN_GOAL_DIST,
    NUM_STATIONS,
    OBS_DIM,
    POPULATION_SIZE,
    SAFETY_STYLE_BASE,
    SAFETY_STYLE_SPREAD,
    STD_ANNEAL_ITERS,
    STD_CAP_END,
    STYLE_CANDIDATES,
    STYLE_NEUTRAL_Z,
    checkpoint_pedestrian_hazards,
    hazard_counts_for_fleet,
    make_realism,
    set_active_realism,
)
from src.uav_epo.envs.drone_env import MultiDroneBuildingEnv
from src.uav_epo.maps import sources as source_module
from src.uav_epo.maps.sources import _RolloutMapStore, get_building_source, make_synthetic_source
from src.uav_epo.training import checkpoints as checkpoint_module
from src.uav_epo.training import epo_trainer as trainer_module
from src.uav_epo.training import evolution as evolution_module
from src.uav_epo.training.checkpoints import latest_training_checkpoint, load_trained_epo_trainer
from src.uav_epo.training.epo_trainer import EPOSelfPlayTrainer, build_trainer
from src.uav_epo.training.gae import compute_gae
from src.uav_epo.visualization.plots import plot_eval_topdown

def _st_gae() -> None:
    r = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0]])
    d = torch.tensor([[0.0, 0.0], [0.0, 0.0], [1.0, 0.0]])
    v = torch.zeros(3, 2)
    ret, adv = compute_gae(r, d, v, torch.tensor([5.0, 5.0]), gamma=1.0, lam=1.0)
    assert torch.allclose(adv[:, 0], torch.tensor([3.0, 2.0, 1.0])), f"agent 0: {adv[:, 0]}"
    assert torch.allclose(adv[:, 1], torch.tensor([5.0, 5.0, 5.0])), f"agent 1 (bootstrapped): {adv[:, 1]}"
    assert torch.allclose(ret, adv + v)

def _st_policy() -> None:
    pol = LatentActorCritic(OBS_DIM, ACTION_DIM, LATENT_DIM).to(DEVICE)
    obs = torch.randn(16, OBS_DIM, device=DEVICE)
    phi = torch.randn(16, LATENT_DIM, device=DEVICE)
    a, lp, v = pol.act(obs, phi)
    assert a.shape == (16, ACTION_DIM) and lp.shape == (16,) and v.shape == (16,)
    lp2, _, v2 = pol.evaluate(obs, phi, a)
    assert torch.allclose(lp, lp2, atol=1e-4) and torch.allclose(v, v2, atol=1e-5), "act / evaluate disagree"
    a1, _, _ = pol.act(obs, phi, deterministic=True)
    a2, _, _ = pol.act(obs, phi, deterministic=True)
    assert torch.equal(a1, a2)
    pol.std_cap = 0.2
    sd = pol._dist(obs, phi).stddev
    assert float(sd.max()) <= 0.2 + 1e-6, "std cap not applied"
    assert sum(p.numel() for p in pol.parameters()) < 100_000, "network unexpectedly large for Colab"
    m1, m2 = pol.mean_action(obs, phi), pol.mean_action(obs, torch.zeros_like(phi))
    assert float((m1 - m2).abs().max()) > 1e-7, "the latent must change the output (FiLM conditioning)"

def _make_test_trainer(population: int = 4, envs: int = 2, drones: int = 3,
                       hazard_mode: str = "off", pedestrian_hazards: bool = False) -> "EPOSelfPlayTrainer":
    src = make_synthetic_source()
    env_list = [MultiDroneBuildingEnv(sources=[src], num_drones=drones, hazard_mode=hazard_mode,
                                     pedestrian_hazards=pedestrian_hazards) for _ in range(envs)]
    return EPOSelfPlayTrainer(env_list, population_size=population, rollout_steps=16, use_wandb=False)

def _st_rollout_and_update() -> None:
    tr = _make_test_trainer()
    tr.pairwise_diversity = True
    master_safety = SAFETY_STYLE_BASE if tr.use_styles else 1.0
    np.testing.assert_allclose(tr.style_table[0], [1.0, master_safety, 1.0])
    tr.envs[0].crop_steps = tr.envs[0].crop_life_cur - 1          # force a map change in env 0 at the first step
    batch, stats = tr.collect_rollout()
    A = tr.num_agents
    assert batch.obs.shape == (16 * A, OBS_DIM) and batch.actions.shape == (16 * A, ACTION_DIM)
    assert int(batch.phi_idx.min()) >= 0 and int(batch.phi_idx.max()) < tr.population_size
    assert torch.isfinite(batch.advantages).all() and torch.isfinite(batch.returns).all()
    assert abs(float(batch.advantages.mean())) < 1e-4, "advantages should be normalised"
    assert stats.get("forced_truncations", 0.0) >= 1.0, "the forced map change was not detected"
    assert abs(float(tr.win_cnt.sum()) - stats.get("episodes", 0.0)) < 1e-6, "forced truncations must not count as episodes"
    w0 = tr.policy.actor.layers[0].weight.detach().clone()
    metrics = tr.update(batch)
    assert all(np.isfinite(v) for v in metrics.values()), metrics
    assert "grad_norm_critic" in metrics
    assert not torch.equal(w0, tr.policy.actor.layers[0].weight.detach()), "policy did not change after update"
    assert "div_dist" in metrics and np.isfinite(metrics["div_dist"]), "the diversity term did not run"
    assert torch.isfinite(tr.phi).all()
    tr.curr_level = 0.0
    tr.set_curriculum(0)
    assert abs(tr.curr_range[1] - CURR_START_DIST) < 1e-6 and tr.policy.std_cap == 1.0
    tr.curr_level = 1.0
    tr.set_curriculum(100)
    assert abs(tr.curr_range[1] - CURR_END_DIST) < 1e-6 and tr.std_anneal_start == 100
    assert tr.policy.std_cap == 1.0, "the std cap must not shrink before the anneal starts"
    tr.set_curriculum(100 + STD_ANNEAL_ITERS)
    assert abs(tr.policy.std_cap - STD_CAP_END) < 1e-6, "std cap must reach its final value"

def _st_evolution() -> None:
    from unittest.mock import patch

    tr = _make_test_trainer(population=6, envs=1)
    cnt = float(MIN_EPISODES_PER_LATENT + 5)
    followers = torch.tensor([0.0, -0.8, -0.2, 0.0, 0.2, 0.9], device=DEVICE)       # index 0 = master (ignored)
    tr.win_cnt[:] = cnt
    tr.win_sum = tr.win_cnt * followers
    tr.win_sq = tr.win_cnt * followers ** 2                                          # zero variance: any gap is significant
    tr.pro_cnt[:] = cnt
    tr.pro_sum = tr.pro_cnt * followers
    tr.pro_sq = tr.pro_cnt * followers ** 2
    tr.style_z[1:] = 0.0
    phi0, z0 = tr.phi.detach().clone(), tr.style_z.clone()
    tr.curr_level = 1.0
    with patch.object(trainer_module, "FREEZE_FOLLOWERS_AT_FINAL_CURRICULUM", True):
        assert tr.follower_replacement_frozen and not tr.maybe_evolve()
    assert torch.equal(tr.phi, phi0) and torch.equal(tr.style_z, z0)
    assert not bool(tr.latent_generation.any()) and bool((tr.win_cnt == cnt).all())
    with patch.object(trainer_module, "FREEZE_FOLLOWERS_AT_FINAL_CURRICULUM", False):
        assert not tr.follower_replacement_frozen
    tr.curr_level = 0.0
    # Exercise two offspring even when the experiment defaults to one.
    with (patch.object(evolution_module, "EVO_REPLACE_FRAC", 0.4),
          patch.object(evolution_module, "PHI_MIN_DIST", math.inf)):
        assert not tr.maybe_evolve() and tr.last_evo_spacing_skips == 2
    assert torch.equal(tr.phi, phi0) and torch.equal(tr.style_z, z0)
    assert bool((tr.win_cnt == cnt).all()) and bool((tr.pro_cnt == cnt).all())
    tr.cur_phi_idx[:] = torch.tensor([1, 1, 3], device=DEVICE)
    tr.new_mission[0] = False
    randn_like = torch.randn_like

    def candidate_noise(tensor):
        if tensor.shape != (STYLE_CANDIDATES, 3):
            return randn_like(tensor)
        noise = torch.zeros_like(tensor)
        noise[1, 0] = 8.0
        noise[2, 0] = -7.0
        return noise

    with (patch.object(evolution_module, "EVO_REPLACE_FRAC", 0.4),
          patch.object(torch, "randn_like", side_effect=candidate_noise)):
        assert tr.maybe_evolve(), "evolution should trigger when the follower spread is large"
    assert torch.equal(phi0[0], tr.phi.detach()[0]) and torch.equal(z0[0], tr.style_z[0]), "master must stay untouched"
    changed = [k for k in range(1, 6) if not torch.equal(phi0[k], tr.phi.detach()[k])]
    assert changed == [1, 2], f"expected the two worst followers (EVO_REPLACE_FRAC) to be replaced, got {changed}"
    assert float(tr.style_z.abs().max()) <= 1.0 + 1e-6, "style genes must stay in [-1, 1]"
    assert torch.equal(tr.style_z[3:], z0[3:])
    assert sorted(tr.style_z[1:3, 0].tolist()) == [-1.0, 1.0], "accepted offspring must repel later candidates"
    assert float(tr.win_cnt[1]) == 0.0 and float(tr.win_cnt[2]) == 0.0, "replaced latents start fresh"
    assert abs(float(tr.win_cnt[3]) - cnt / 2) < 1e-6, "survivors keep half of their window"
    for evidence in (tr.pro_cnt, tr.pro_sum, tr.pro_sq):
        assert not bool(evidence[1:3].any()), "offspring must start with fresh promotion evidence"
    tr.rollout_steps = 1
    tr.envs[0].agent_steps[:] = tr.envs[0].max_episode_steps - 1
    _, stats = tr.collect_rollout()
    assert stats["episodes"] == 3.0
    assert float(tr.win_cnt[1]) == 1.0 and float(tr.pro_cnt[1]) == 1.0, "only the fresh mission can credit offspring"
    assert float(tr.pro_cnt[3]) == cnt + 1.0
    tr.win_cnt[:] = 3.0                                                              # too few episodes: the ranking would be noise
    tr.win_sum = tr.win_cnt * followers
    assert not tr.maybe_evolve(), "no selection with too few episodes per latent"
    tr.win_cnt[:] = cnt
    tr.win_sum = tr.win_cnt * 0.5                                                    # all followers alike
    tr.win_sq = tr.win_cnt * 0.25
    assert not tr.maybe_evolve(), "no evolution when all followers perform alike"

def _st_variants() -> None:
    kw = dict(num_envs=1, num_drones=2, use_wandb=False)
    t_ppo = build_trainer(["synthetic"], variant="ppo", **kw)
    assert t_ppo.population_size == 1 and not t_ppo.use_evolution and not t_ppo.use_styles
    neutral = torch.tensor(STYLE_NEUTRAL_Z, device=DEVICE)
    t_lat = build_trainer(["synthetic"], variant="latent", **kw)
    assert t_lat.population_size == POPULATION_SIZE and not t_lat.use_styles and not t_lat.use_evolution and not t_lat.use_diversity
    for baseline in (t_ppo, t_lat):
        baseline.curr_level = 1.0
        assert not baseline.follower_replacement_frozen and not baseline.maybe_evolve()
        np.testing.assert_allclose(baseline.style_table, np.ones((baseline.population_size, 3)))
    assert torch.allclose(t_lat.style_z, neutral.repeat(POPULATION_SIZE, 1)), "latent variant must use neutral styles"
    t_epo = build_trainer(["synthetic"], variant="epo", **kw)
    assert t_epo.use_styles and t_epo.use_evolution and t_epo.use_diversity and torch.allclose(t_epo.style_z[0], neutral)
    assert float(t_epo.style_z[1:].abs().sum()) > 0.0, "epo followers need non-neutral styles"
    t_epo.style_z[1:4, 1] = torch.tensor([-1.0, 0.0, 1.0], device=DEVICE)
    t_epo._refresh_style_table()
    expected = [SAFETY_STYLE_BASE - SAFETY_STYLE_SPREAD, SAFETY_STYLE_BASE, SAFETY_STYLE_BASE + SAFETY_STYLE_SPREAD]
    np.testing.assert_allclose(t_epo.style_table[1:4, 1], expected)

def _st_checkpoint() -> None:
    from unittest.mock import patch

    with (tempfile.TemporaryDirectory() as tmp,
      patch.object(trainer_module, "MODEL_DIR", Path(tmp)),
      patch.object(checkpoint_module, "MODEL_DIR", Path(tmp))):
        tr = _make_test_trainer(population=3, envs=1)
        path = tr.save("selftest")
        ckpt = torch.load(path, map_location="cpu")
        for k in ("policy_state_dict", "phi", "style_z", "fitness", "config", "optimizer_state_dict", "curriculum"):
            assert k in ckpt, f"checkpoint misses {k}"
        assert tuple(ckpt["phi"].shape) == (3, LATENT_DIM) and tuple(ckpt["style_z"].shape) == (3, 3)
        assert int(ckpt["config"]["obs_dim"]) == OBS_DIM

        hazard_tr = _make_test_trainer(population=3, envs=1, drones=1, hazard_mode="ppo")
        hazard_tr.iteration = 24
        hazard_tr.hazard_stage = 2
        for kind, policy in hazard_tr.hazard_policies.items():
            loss = sum(parameter.square().mean() for parameter in policy.parameters())
            hazard_tr.hazard_optimizers[kind].zero_grad(set_to_none=True)
            loss.backward()
            hazard_tr.hazard_optimizers[kind].step()
        path = hazard_tr.save("hazard_selftest")
        hazard_ckpt = torch.load(path, map_location="cpu")
        assert hazard_ckpt["config"]["hazard_config"]["schema_version"] == 2
        hazard_config = hazard_ckpt["config"]["hazard_config"]
        assert hazard_config["stage_counts_per_type"] == {
            str(stage): {"birds": hazard_counts_for_fleet(1, stage)[0], "pedestrians": 0}
            for stage in range(MAX_HAZARD_STAGE + 1)
        }
        assert hazard_config["stage_total_for_fleet"] == {
            str(stage): hazard_counts_for_fleet(1, stage)[0] for stage in range(MAX_HAZARD_STAGE + 1)
        }
        assert not hazard_config["pedestrian_hazards"]
        assert not checkpoint_pedestrian_hazards({"hazard_config": {**hazard_config, "pedestrian_hazards": True}})
        assert hazard_ckpt["config"]["hazard_config"]["feature_names"][-2:] == ["type_encoding", "valid"]
        assert set(hazard_ckpt["hazard_optimizer_state_dicts"]) == {"bird"}
        assert hazard_ckpt["curriculum"]["hazard_stage"] == 2
        resumed = _make_test_trainer(population=3, envs=1, drones=1, hazard_mode="ppo")
        resumed.resume_from(path)
        assert resumed.iteration == 24 and resumed.hazard_stage == 2
        for kind in hazard_tr.hazard_policies:
            assert resumed.hazard_optimizers[kind].state
            for name, value in hazard_tr.hazard_policies[kind].state_dict().items():
                assert torch.equal(value, resumed.hazard_policies[kind].state_dict()[name])

        legacy = dict(ckpt)
        legacy["config"] = dict(legacy["config"])
        legacy["config"].pop("hazard_mode", None)
        legacy["config"].pop("hazard_config", None)
        legacy.pop("hazard_policy_state_dict", None)
        legacy.pop("hazard_optimizer_state_dicts", None)
        torch.save(legacy, path)
        loaded_legacy = load_trained_epo_trainer(str(path), ["synthetic"])
        assert loaded_legacy.envs[0].hazard_mode == "off"
        assert loaded_legacy.obs_dim == OBS_DIM

        legacy_latest = tr.save("latest")
        assert latest_training_checkpoint() == legacy_latest
        tr.model_dir = Path(tmp) / "run-checkpoint-selftest"
        run_latest = tr.save("latest")
        os.utime(legacy_latest, (1, 1))
        assert latest_training_checkpoint() == run_latest
        previous = run_latest.read_bytes()
        with patch.object(torch, "save", side_effect=OSError("simulated checkpoint write failure")):
            try:
                tr.save("latest")
            except OSError:
                pass
            else:
                raise AssertionError("checkpoint write error should propagate")
        assert run_latest.read_bytes() == previous
        assert not list(tr.model_dir.glob("*.tmp"))

def _st_curriculum_gate() -> None:
    tr = _make_test_trainer()
    tr.succ_ema = 0.9
    assert not tr.advance_curriculum(5, {"episodes": 2.0, "successes": 0.0}), "too few episodes must not update the gate"
    assert tr.succ_ema == 0.9
    tr.succ_ema = 0.2
    assert not tr.advance_curriculum(20, {"episodes": 50.0, "successes": 10.0}) and tr.curr_level == 0.0
    tr.succ_ema = 0.9
    assert tr.advance_curriculum(30, {"episodes": 50.0, "successes": 45.0}), "good success must advance the curriculum"
    assert abs(tr.curr_level - GATE_STEP) < 1e-9
    tr.succ_ema = 0.9
    assert not tr.advance_curriculum(31, {"episodes": 50.0, "successes": 45.0}), "no second advance within GATE_INTERVAL"
    assert tr.advance_curriculum(30 + GATE_INTERVAL, {"episodes": 50.0, "successes": 45.0})

def _st_goal_constants() -> None:
    """The first curriculum stage must be satisfiable: MIN_GOAL_DIST plus a 50 m margin fits under the starting cap."""
    assert MIN_GOAL_DIST + 50.0 <= CURR_START_DIST <= CURR_END_DIST, (MIN_GOAL_DIST, CURR_START_DIST, CURR_END_DIST)
    assert NUM_STATIONS >= 5 and 0.0 < MASTER_PROB <= 1.0

def _st_eval_restores_rng() -> None:
    from unittest.mock import patch

    tr = _make_test_trainer(population=2, envs=1, drones=2)
    before, py_before = np.random.get_state(), random.getstate()
    ev = tr.evaluate_master(steps=15, n_crops=2)
    after = np.random.get_state()
    assert before[0] == after[0] and np.array_equal(before[1], after[1]) and before[2:] == after[2:]
    assert py_before == random.getstate()
    assert {"eval_success", "eval_collision", "eval_episodes", "eval_collision_drone",
            "eval_collision_building", "eval_collision_small_obstacle", "eval_collision_boundary",
            "eval_collision_hazard"} <= set(ev)
    eval_sources = [make_synthetic_source(seed=seed) for seed in (201, 202, 203)]
    for i, source in enumerate(eval_sources):
        source.name = f"synthetic_eval_{i}"
    tr.eval_env = tr.envs[0].make_copy(sources=eval_sources)
    recorded = tr.evaluate_master(steps=15, record=True)
    trajectories = recorded.pop("_trajectories")
    assert [traj["crop_number"] for traj in trajectories] == list(range(1, EVAL_CROPS + 1))
    assert recorded["eval_crops"] == EVAL_CROPS
    assert [traj["map_name"] for traj in trajectories] == [
        eval_sources[i % len(eval_sources)].name for i in range(EVAL_CROPS)
    ]
    assert tr.eval_env.sources == eval_sources
    assert recorded == tr.evaluate_master(steps=15)
    tr.promotion_env = tr.envs[0].make_copy()
    reset = tr.promotion_env.reset
    starts = []

    def capture_start():
        obs, info = reset()
        starts.append(obs.copy())
        return obs, info

    with patch.object(tr.promotion_env, "reset", side_effect=capture_start):
        for latent in (0, 1):
            paired = tr.evaluate_master(steps=1, n_crops=2, phi_index=latent, initial_missions_only=True)
            assert paired["eval_episodes"] == 4
    np.testing.assert_array_equal(starts[:2], starts[2:])
    starts.clear()
    with patch.object(tr.promotion_env, "reset", side_effect=capture_start), patch.object(
            tr.policy, "mean_action", wraps=tr.policy.mean_action) as act:
        tr.evaluate_master(steps=1, n_crops=2, promotion_fleet="uniform")
        mixed = tr.evaluate_master(steps=1, n_crops=2, phi_index=1, promotion_fleet="mixed")
        assert all(torch.equal(call.args[1], tr.phi[0].expand(2, -1)) for call in act.call_args_list[:2])
        assert torch.equal(act.call_args_list[2].args[1], tr.phi[[1, 0]])
        assert torch.equal(act.call_args_list[3].args[1], tr.phi[[0, 1]])
    np.testing.assert_array_equal(starts[:2], starts[2:])
    assert mixed["_crop_near_pad_pairs"].shape == (2,) and mixed["completions_per_drone_hour"] == 0.0
    for traj in trajectories:
        assert traj["buildings"] and traj["track"].shape == (16, 2, 3)
        fig = plot_eval_topdown(traj)
        assert len(fig.axes[0].patches) == len(traj["buildings"])

def _st_worker_promotion_cache() -> None:
    from unittest.mock import Mock, patch

    settings = dict(num_envs=1, num_drones=2, population_size=4, seed=19, use_wandb=False, hazard_mode="ppo")
    serial = build_trainer(["synthetic"], **settings)
    store = _RolloutMapStore()
    process = None
    try:
        loader = Mock(wraps=get_building_source)
        with patch.object(source_module, "get_building_source", loader):
            process = build_trainer(["synthetic"], step_backend="process", rollout_map_store=store,
                                    **{**settings, "num_envs": 2})
            control = build_trainer(["synthetic"], step_backend="process", rollout_map_store=store, **settings)
        try:
            loader.assert_called_once_with("synthetic")
            mapped = store.open_source("synthetic", store.paths["synthetic"])
            try:
                original = serial.envs[0].sources[0]
                for field in store._ARRAY_FIELDS:
                    array = getattr(mapped, field)
                    assert not array.flags.writeable
                    np.testing.assert_array_equal(array, getattr(original, field))
                assert mapped.polygons[0].equals_exact(original.polygons[0], tolerance=0)
                del array
            finally:
                del mapped
            kwargs = dict(steps=3, n_crops=2, phi_index=1, promotion_fleet="mixed")
            with patch.object(serial.policy, "mean_action", wraps=serial.policy.mean_action) as serial_act:
                expected = serial.evaluate_master(**kwargs)
            loader = Mock(side_effect=AssertionError("promotion should not load maps in the parent process"))
            with patch.object(trainer_module, "get_building_source", loader), patch.object(
                    process.policy, "mean_action", wraps=process.policy.mean_action) as worker_act:
                actual = process.evaluate_master(**kwargs)
            assert process.promotion_env is None
            assert len(serial_act.call_args_list) == len(worker_act.call_args_list) == 6
            for local, remote in zip(serial_act.call_args_list, worker_act.call_args_list, strict=True):
                torch.testing.assert_close(local.args[0], remote.args[0], atol=0, rtol=0)
            np.testing.assert_array_equal(actual.pop("_crop_near_pad_pairs"), expected.pop("_crop_near_pad_pairs"))
            assert actual == expected
            worker_obs, worker_hazards = process.rollout_workers.envs[0].request("reset", None)
            control_obs, control_hazards = control.rollout_workers.envs[0].request("reset", None)
            np.testing.assert_array_equal(worker_obs, control_obs)
            np.testing.assert_array_equal(worker_hazards, control_hazards)
        finally:
            control.close()
        assert store.paths["synthetic"].is_dir(), "closing one trainer must keep the shared files available"
    finally:
        if process is not None:
            process.close()
        store.close()
        serial.close()
    assert not Path(store.directory.name).exists()

def _st_wandb_logging_failure() -> None:
    from unittest.mock import Mock, call, patch

    trainer = EPOSelfPlayTrainer.__new__(EPOSelfPlayTrainer)
    client = Mock()
    log = {"eval/success": 0.75}
    trajectories = [{"crop_number": 1, "map_name": "synthetic"}]
    with (patch.object(config, "wandb", client),
      patch.object(trainer_module, "wandb", client),
      patch.object(trainer_module, "plot_eval_topdown", Mock())):
        upload = {**log, "eval/trajectories": [client.Image.return_value]}
        client.log.side_effect = [FileNotFoundError("missing W&B image"), None,
                                  ConnectionError("connection lost"), None]
        trainer._log_wandb_iteration(log, 1, trajectories)
        trainer._log_wandb_iteration(log, 2, [])
        trainer._log_wandb_iteration(log, 3, trajectories)
        assert client.log.call_args_list == [
            call(upload, step=1), call(log, step=1), call(log, step=2), call(upload, step=3),
        ]

        client.Image.side_effect = FileNotFoundError("W&B image creation failed")
        client.log.side_effect = None
        trainer._log_wandb_iteration(log, 4, trajectories)
        assert client.log.call_args == call(log, step=4)

def _st_realism_training() -> None:
    old = config.ACTIVE_REALISM
    set_active_realism(make_realism("on"))
    try:
        tr = _make_test_trainer(population=3, envs=1, drones=3)
        assert tr.realism.enabled and tr.real_scale == 0.0, "noise must start switched off (curriculum ramp)"
        tr.curr_level = 1.0
        tr.set_curriculum(1)
        assert tr.real_scale == 1.0 and tr.envs[0].real_scale == 1.0
        batch, stats = tr.collect_rollout()
        assert torch.isfinite(batch.obs).all() and stats.get("wind", 0.0) >= 0.0
        metrics = tr.update(batch)
        assert all(np.isfinite(v) for v in metrics.values())
        assert tr.evaluate_master(steps=10, n_crops=1)["eval_episodes"] >= 0
    finally:
        set_active_realism(old)

def _st_latent_divergence() -> None:
    tr = _make_test_trainer(population=4, envs=1, drones=3)
    d = tr.latent_divergence(tr.cur_obs)
    assert {"div_master", "div_pairwise", "div_over_std", "value_div"} <= set(d) and all(np.isfinite(v) for v in d.values()), d
    assert d["div_master"] > 0.0, "different latents should change the action"
    assert tr.latent_divergence(tr.cur_obs[:1]) is not None
    py_state, np_state = random.getstate(), np.random.get_state()
    with torch.no_grad():
        tr.phi[2].copy_(tr.phi[1])
    encounter = tr.encounter_divergence()
    assert encounter == {"div_pairwise_min": 0.0, "div_pairwise_min_phi_a": 1, "div_pairwise_min_phi_b": 2}
    assert tr.encounter_divergence() == encounter
    assert torch.equal(tr.encounter_obs, tr._fixed_encounter_observations())
    np_after = np.random.get_state()
    assert py_state == random.getstate()
    assert np.array_equal(np_state[1], np_after[1]) and np_state[2:] == np_after[2:]
    one = _make_test_trainer(population=1, envs=1, drones=2)
    assert one.latent_divergence(one.cur_obs) == {}
    assert one.encounter_divergence() == {}
    assert one.best_latent_index() == 0

def _st_promotion() -> None:
    from unittest.mock import call, patch

    tr = _make_test_trainer(population=4, envs=1, drones=2)
    tr.curr_level = 1.0
    cnt = float(MIN_EPISODES_PER_LATENT + 100)
    means = torch.tensor([0.0, 0.5, 0.6, 0.7], device=DEVICE)
    def seed_promotion_window() -> None:
        tr.pro_cnt[:] = cnt
        tr.pro_cnt[3] = 3.0
        tr.pro_sum = tr.pro_cnt * means
        tr.pro_sq = tr.pro_cnt * (means ** 2 + 0.25)

    seed_promotion_window()
    tr.style_z[2] = torch.tensor([0.5, -0.5, 0.2], device=DEVICE)
    master = {"_crop_near_pad_pairs": np.array([2, 2, 2]), "near_pad_pairs_per_drone_hour": 2.0,
              "completions_per_drone_hour": 15.0}
    challenger = {"_crop_near_pad_pairs": np.array([1, 1, 1]), "near_pad_pairs_per_drone_hour": 1.0,
                  "completions_per_drone_hour": 15.0}
    with patch.object(trainer_module, "FREEZE_FOLLOWERS_AT_FINAL_CURRICULUM", True), \
         patch.object(tr, "evaluate_master", side_effect=[master, challenger, challenger]) as evaluate:
        assert tr.follower_replacement_frozen
        assert tr.maybe_promote() and tr.last_promoted == 2
        assert evaluate.call_args_list == [call(promotion_fleet="uniform"),
                                           call(phi_index=2, promotion_fleet="mixed"),
                                           call(phi_index=2, promotion_fleet="uniform")]
    assert tr.promotion_metrics["promotion/uniform_near_pad_pairs_per_drone_hour"] == 1.0
    assert torch.equal(tr.phi[0], tr.phi[2]) and torch.equal(tr.style_z[0], tr.style_z[2])
    assert int(tr.latent_generation[0]) == 1
    assert not bool(tr.pro_cnt[:3].any()) and float(tr.pro_cnt[3]) == 3.0
    seed_promotion_window()
    with patch.object(tr, "evaluate_master", side_effect=[master, master]) as evaluate:
        assert not tr.maybe_promote(), "an unchanged collision rate should not pass the mixed-fleet check"
        assert evaluate.call_count == 2
    seed_promotion_window()
    slower_fleet = {**challenger, "completions_per_drone_hour": 14.0}
    with patch.object(tr, "evaluate_master", side_effect=[master, challenger, slower_fleet]):
        assert not tr.maybe_promote(), "promotion should also require preserved mission throughput"
    tr.pro_cnt[:] = cnt                                                # all alike: no promotion
    tr.pro_sum = tr.pro_cnt * 0.4
    tr.pro_sq = tr.pro_cnt * 0.41
    assert not tr.maybe_promote()
    tr.pro_cnt[:] = 3.0                                                # too few episodes
    assert not tr.maybe_promote()


def _st_checkpoint_eval_distance() -> None:
    from types import SimpleNamespace
    from unittest.mock import Mock

    trainer = SimpleNamespace(
        curr_level=1.0,
        curr_range=(MIN_GOAL_DIST, CURR_END_DIST - 27.5),
        use_wandb=False,
        encounter_divergence=dict,
        evaluate_master=Mock(side_effect=[
            {"eval_success": 1.0, "eval_collision": 0.0, "eval_episodes": 10},
            {"eval_success": 0.8, "eval_collision": 0.2, "eval_episodes": 10},
        ]),
        eval_hist=[],
        best_eval=-1.0,
        best_saved=False,
        save=Mock(),
    )
    EPOSelfPlayTrainer._evaluate_training_iteration(trainer, 1, {})
    assert trainer.eval_hist == [(False, 1.0)]
    trainer.save.assert_not_called()

    trainer.curr_range = (MIN_GOAL_DIST, CURR_END_DIST)
    EPOSelfPlayTrainer._evaluate_training_iteration(trainer, EVAL_EVERY, {})
    assert trainer.best_saved and trainer.best_eval == 0.8
    trainer.save.assert_called_once_with("best")
