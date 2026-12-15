#!/usr/bin/env python3

import copy
import glob
import os
import pickle as pkl

import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

from serl_launcher.agents.continuous.bc import ResidualBCAgent
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
from serl_launcher.utils.launcher import (
    make_residual_bc_agent,
    make_wandb_logger,
)

from experiments.config import DefaultTrainingConfig
from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string(
    "exp_name", "agile_hardware", "Name of experiment corresponding to folder."
)
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_multi_string(
    "demo_path",
    "/home/dexforce/real-world-rl/datasets/hardware_insert_task/success_data/combined_transitions_1_45.pkl",
    "Path(s) or glob(s) to residual demo data.",
)
flags.DEFINE_string(
    "bc_checkpoint_path",
    "/home/dexforce/real-world-rl/examples/hardware_checkpoints_ftc",
    "Path to save residual BC checkpoints.",
)
flags.DEFINE_integer("train_steps", 20000, "Number of residual BC training steps.")
flags.DEFINE_integer(
    "checkpoint_period", 0, "Save period. 0 saves only the final checkpoint."
)
flags.DEFINE_boolean(
    "include_dof_pos",
    True,
    "Include dof_pos in flattened state. Keep this aligned with train_residual_rl.py.",
)
flags.DEFINE_boolean("debug", False, "Debug mode.")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def _expand_demo_paths(paths):
    expanded_paths = []
    for path in paths:
        matches = glob.glob(path)
        if matches:
            expanded_paths.extend(matches)
        elif os.path.exists(path):
            expanded_paths.append(path)
    return expanded_paths


def _promote_images(obs):
    if "images" not in obs:
        return obs

    obs = obs.copy()
    for key, value in obs["images"].items():
        obs[key] = value
    del obs["images"]
    return obs


def _flatten_state(obs, include_dof_pos=False):
    if not isinstance(obs.get("state"), dict):
        return obs

    state = obs["state"]
    state_keys = ["tcp_pose", "tcp_vel"]
    if include_dof_pos and "dof_pos" in state:
        state_keys.append("dof_pos")
    state_keys.extend([key for key in ("tcp_force", "tcp_torque") if key in state])

    obs = obs.copy()
    obs["state"] = np.concatenate([state[key] for key in state_keys], axis=-1)
    return obs


def _prepare_residual_transition(transition):
    transition = copy.deepcopy(transition)

    transition["observations"] = _flatten_state(
        _promote_images(transition["observations"]),
        include_dof_pos=FLAGS.include_dof_pos,
    )
    transition["next_observations"] = _flatten_state(
        _promote_images(transition["next_observations"]),
        include_dof_pos=FLAGS.include_dof_pos,
    )

    if "base_actions" not in transition:
        raise KeyError("Residual BC requires base_actions in the demo transition.")

    base_actions = np.asarray(transition["base_actions"], dtype=np.float32).reshape(-1)[
        :6
    ]
    if "residual_actions" in transition:
        residual_actions = np.asarray(
            transition["residual_actions"], dtype=np.float32
        ).reshape(-1)[:6]
    else:
        final_actions = np.asarray(transition["actions"], dtype=np.float32).reshape(-1)[
            :6
        ]
        residual_actions = final_actions - base_actions

    transition["base_actions"] = base_actions
    transition["actions"] = residual_actions
    transition["rewards"] = np.asarray(transition.get("rewards", 0.0), dtype=np.float32)
    transition["dones"] = bool(transition.get("dones", transition.get("done", False)))
    transition["masks"] = np.asarray(
        transition.get("masks", 1.0 - float(transition["dones"])),
        dtype=np.float32,
    )

    return transition


def _make_fake_env(config):
    env_kwargs = {
        "fake_env": True,
        "save_video": False,
        "controller": None,
        "stack_obs_num": 1,
    }
    for classifier in (False, True):
        try:
            return config.get_environment(classifier=classifier, **env_kwargs)
        except TypeError:
            fallback_kwargs = env_kwargs.copy()
            fallback_kwargs.pop("stack_obs_num")
            try:
                return config.get_environment(classifier=classifier, **fallback_kwargs)
            except UnboundLocalError:
                continue
        except UnboundLocalError:
            continue
    raise RuntimeError("Failed to create fake environment for residual BC.")


def train(
    bc_agent: ResidualBCAgent,
    bc_replay_buffer,
    config: DefaultTrainingConfig,
    wandb_logger=None,
):
    bc_replay_iterator = bc_replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size,
            "pack_obs_and_next_obs": False,
        },
        device=sharding.replicate(),
    )

    for step in tqdm.tqdm(
        range(FLAGS.train_steps),
        dynamic_ncols=True,
        desc="residual_bc_pretraining",
    ):
        batch = next(bc_replay_iterator)
        bc_agent, bc_update_info = bc_agent.update(batch)
        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log({"residual_bc": bc_update_info}, step=step)
        if (
            FLAGS.checkpoint_period > 0
            and step > 0
            and step % FLAGS.checkpoint_period == 0
        ):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.bc_checkpoint_path),
                bc_agent.state,
                step=step,
                keep=20,
            )

    checkpoints.save_checkpoint(
        os.path.abspath(FLAGS.bc_checkpoint_path),
        bc_agent.state,
        step=FLAGS.train_steps,
        keep=20,
    )
    print_green("residual bc pretraining done and saved checkpoint")


def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    assert config.batch_size % num_devices == 0

    env = _make_fake_env(config)
    env = RecordEpisodeStatistics(env)

    sample_action = (
        env.temp_action_space.sample()
        if hasattr(env, "temp_action_space")
        else env.action_space.sample()
    )
    bc_agent: ResidualBCAgent = make_residual_bc_agent(
        seed=FLAGS.seed,
        sample_obs=env.observation_space.sample(),
        sample_action=sample_action,
        image_keys=config.image_keys,
        encoder_type=config.encoder_type,
    )

    bc_agent = jax.device_put(jax.tree_map(jnp.array, bc_agent), sharding.replicate())

    bc_replay_buffer = MemoryEfficientReplayBufferDataStore(
        env.observation_space,
        (
            env.temp_action_space
            if hasattr(env, "temp_action_space")
            else env.action_space
        ),
        capacity=config.replay_buffer_capacity,
        image_keys=config.image_keys,
        residual_rl=True,
    )

    demo_paths = _expand_demo_paths(FLAGS.demo_path)
    if not demo_paths:
        raise FileNotFoundError(f"No demo files matched {FLAGS.demo_path}")

    skipped = 0
    for path in demo_paths:
        with open(path, "rb") as f:
            transitions = pkl.load(f)
        for transition in transitions:
            try:
                transition = _prepare_residual_transition(transition)
            except KeyError:
                skipped += 1
                continue
            if np.linalg.norm(transition["actions"]) > 0.0:
                bc_replay_buffer.insert(transition)

    print_green(f"residual bc replay buffer size: {len(bc_replay_buffer)}")
    if skipped:
        print(f"skipped {skipped} transitions without base_actions")
    if len(bc_replay_buffer) == 0:
        raise ValueError("Residual BC replay buffer is empty.")

    wandb_logger = make_wandb_logger(
        project="hil-serl_residual_bc",
        description=FLAGS.exp_name,
        debug=FLAGS.debug,
    )

    print_green("starting residual bc learner loop")
    train(
        bc_agent=bc_agent,
        bc_replay_buffer=bc_replay_buffer,
        wandb_logger=wandb_logger,
        config=config,
    )


if __name__ == "__main__":
    app.run(main)
