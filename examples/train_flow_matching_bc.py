#!/usr/bin/env python3

import copy
import glob
import os
import pickle as pkl
import time

import gymnasium as gym
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

from serl_launcher.agents.continuous.flow_matching_bc import FlowMatchingBCAgent
from serl_launcher.data.action_chunking import build_action_chunks
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore
from serl_launcher.utils.launcher import (
    make_flow_matching_bc_agent,
    make_wandb_logger,
)
from serl_launcher.wrappers.chunking import space_stack

from experiments.config import DefaultTrainingConfig
from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("robot_name", "ROBOT2", "Robot used for real-world evaluation.")
flags.DEFINE_string("exp_name", "agile_hardware", "Experiment configuration name.")
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_multi_string(
    "demo_path",
    "/home/dexforce/real-world-rl/datasets/hardware_insert_task2/agile_hardware_data_39_demos_2026-07-03_16-12-59.pkl",
    "Path(s) or glob(s) to demonstration pickle files.",
)
flags.DEFINE_string(
    "bc_checkpoint_path",
    "/home/dexforce/real-world-rl/examples/flow_matching_bc_checkpoints",
    "Checkpoint directory.",
)
flags.DEFINE_integer("train_steps", 20_0000, "Number of training updates.")
flags.DEFINE_integer(
    "checkpoint_period", 20_000, "Checkpoint save period; 0 disables periodic saves."
)
flags.DEFINE_integer("eval_n_trajs", 0, "Number of real-world evaluation episodes.")
flags.DEFINE_bool("save_video", False, "Save evaluation videos.")
flags.DEFINE_integer(
    "chunk_size", 5, "Number of future actions predicted by the policy."
)
flags.DEFINE_integer(
    "exec_horizon", 5, "Number of predicted actions executed before replanning."
)
flags.DEFINE_integer("denoise_steps", 10, "Euler integration steps for flow sampling.")
flags.DEFINE_enum(
    "action_source",
    "auto",
    ["auto", "actions", "residual_actions"],
    "Demo field used as the BC target. Auto prefers residual_actions when present.",
)
flags.DEFINE_boolean(
    "include_dof_pos",
    True,
    "Include dof_pos when flattening dictionary observations.",
)
flags.DEFINE_boolean("debug", False, "Disable external logging.")

devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(message):
    print("\033[92m {}\033[00m".format(message))


def _expand_demo_paths(paths):
    expanded_paths = []
    for path in paths:
        matches = sorted(glob.glob(path))
        if matches:
            expanded_paths.extend(matches)
        elif os.path.exists(path):
            expanded_paths.append(path)
    return expanded_paths


def _promote_images(observation):
    if "images" not in observation:
        return observation

    observation = observation.copy()
    for key, value in observation["images"].items():
        observation[key] = value
    del observation["images"]
    return observation


def _flatten_state(observation, include_dof_pos):
    if not isinstance(observation.get("state"), dict):
        return observation

    state = observation["state"]
    state_keys = [key for key in ("tcp_pose", "tcp_vel") if key in state]
    if include_dof_pos and "dof_pos" in state:
        state_keys.append("dof_pos")
    state_keys.extend(key for key in ("tcp_force", "tcp_torque") if key in state)
    if not state_keys:
        raise KeyError("No supported proprioception fields found in observation state")

    observation = observation.copy()
    observation["state"] = np.concatenate([state[key] for key in state_keys], axis=-1)
    return observation


def _select_action(transition, action_dim):
    if FLAGS.action_source == "auto":
        action_key = (
            "residual_actions" if "residual_actions" in transition else "actions"
        )
    else:
        action_key = FLAGS.action_source
    if action_key not in transition:
        raise KeyError(f"Demo transition does not contain {action_key!r}")

    action = np.asarray(transition[action_key], dtype=np.float32).reshape(-1)
    if action.size < action_dim:
        raise ValueError(
            f"Action has {action.size} values, but the environment expects {action_dim}"
        )
    return action[:action_dim]


def _prepare_transition(transition, action_dim):
    transition = copy.deepcopy(transition)
    transition["observations"] = _flatten_state(
        _promote_images(transition["observations"]), FLAGS.include_dof_pos
    )
    transition["next_observations"] = _flatten_state(
        _promote_images(transition["next_observations"]), FLAGS.include_dof_pos
    )
    transition["actions"] = _select_action(transition, action_dim)

    done = bool(
        transition.get("dones", transition.get("done", False))
        or transition.get("truncated", False)
    )
    transition["dones"] = done
    transition["rewards"] = np.asarray(
        transition.get("rewards", transition.get("reward", 0.0)), dtype=np.float32
    )
    transition["masks"] = np.asarray(
        transition.get("masks", 1.0 - float(done)), dtype=np.float32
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
    raise RuntimeError("Failed to create a fake environment for flow-matching BC")


def _make_real_env(config):
    from agile_control import SimpleRobotController

    controller = SimpleRobotController(FLAGS.robot_name)
    controller.initialize_robot()
    time.sleep(1)
    return config.get_environment(
        fake_env=False,
        save_video=FLAGS.save_video,
        classifier=True,
        controller=controller,
        stack_obs_num=1,
    )


def _load_demos(replay_buffer, paths, action_dim):
    inserted = 0
    for path in paths:
        with open(path, "rb") as file:
            transitions = pkl.load(file)

        prepared = [
            _prepare_transition(transition, action_dim) for transition in transitions
        ]
        chunks = build_action_chunks(
            [transition["actions"] for transition in prepared],
            [transition["dones"] for transition in prepared],
            FLAGS.chunk_size,
        )
        for transition, action_chunk in zip(prepared, chunks):
            transition["actions"] = action_chunk
            replay_buffer.insert(transition)
            inserted += 1
    return inserted


def train(agent, replay_buffer, config: DefaultTrainingConfig, wandb_logger=None):
    replay_iterator = replay_buffer.get_iterator(
        sample_args={
            "batch_size": config.batch_size,
            "pack_obs_and_next_obs": False,
        },
        device=sharding.replicate(),
    )
    for step in tqdm.tqdm(
        range(FLAGS.train_steps),
        dynamic_ncols=True,
        desc="flow_matching_bc",
    ):
        batch = next(replay_iterator)
        agent, update_info = agent.update(batch)
        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log({"flow_matching_bc": update_info}, step=step)
        if (
            FLAGS.checkpoint_period > 0
            and step > 0
            and step % FLAGS.checkpoint_period == 0
        ):
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.bc_checkpoint_path),
                agent.state,
                step=step,
                keep=5,
            )

    checkpoints.save_checkpoint(
        os.path.abspath(FLAGS.bc_checkpoint_path),
        agent.state,
        step=FLAGS.train_steps,
        keep=5,
    )
    print_green("flow-matching BC training complete")


def evaluate(env, agent, sampling_rng):
    success_count = 0
    execution_horizon = min(FLAGS.exec_horizon, FLAGS.chunk_size)
    for episode in range(FLAGS.eval_n_trajs):
        observation, _ = env.reset()
        done = False
        while not done:
            sampling_rng, action_rng = jax.random.split(sampling_rng)
            action_chunk = agent.sample_actions(
                observations=observation, seed=action_rng
            )
            action_chunk = np.asarray(jax.device_get(action_chunk))
            for action in action_chunk[:execution_horizon]:
                observation, reward, terminated, truncated, _ = env.step(action)
                done = bool(terminated or truncated)
                if done:
                    success_count += int(reward > 0)
                    break
        print(f"successes: {success_count}/{episode + 1}")
    print(f"success rate: {success_count / FLAGS.eval_n_trajs:.3f}")


def main(_):
    if FLAGS.exec_horizon < 1 or FLAGS.exec_horizon > FLAGS.chunk_size:
        raise ValueError("exec_horizon must be in [1, chunk_size]")

    if FLAGS.exp_name not in CONFIG_MAPPING:
        raise ValueError(f"Unknown experiment: {FLAGS.exp_name}")
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    if config.batch_size % num_devices:
        raise ValueError("batch size must be divisible by the number of JAX devices")

    eval_mode = FLAGS.eval_n_trajs > 0
    checkpoint_path = os.path.abspath(FLAGS.bc_checkpoint_path)
    if eval_mode and checkpoints.latest_checkpoint(checkpoint_path) is None:
        raise FileNotFoundError(f"No checkpoint found in {checkpoint_path}")

    env = _make_real_env(config) if eval_mode else _make_fake_env(config)
    env = RecordEpisodeStatistics(env)
    base_action_space = (
        env.temp_action_space if hasattr(env, "temp_action_space") else env.action_space
    )
    if (
        not isinstance(base_action_space, gym.spaces.Box)
        or len(base_action_space.shape) != 1
    ):
        raise TypeError("Flow-matching BC requires a one-dimensional Box action space")

    agent: FlowMatchingBCAgent = make_flow_matching_bc_agent(
        seed=FLAGS.seed,
        sample_obs=env.observation_space.sample(),
        sample_action=base_action_space.sample(),
        image_keys=config.image_keys,
        encoder_type=config.encoder_type,
        chunk_size=FLAGS.chunk_size,
        denoise_steps=FLAGS.denoise_steps,
    )
    agent = jax.device_put(jax.tree_map(jnp.array, agent), sharding.replicate())

    if eval_mode:
        restored_state = checkpoints.restore_checkpoint(checkpoint_path, agent.state)
        agent = agent.replace(state=restored_state)
        evaluate(env, agent, jax.random.PRNGKey(FLAGS.seed))
        return

    demo_paths = _expand_demo_paths(FLAGS.demo_path)
    if not demo_paths:
        raise FileNotFoundError(f"No demo files matched {FLAGS.demo_path}")

    chunk_action_space = space_stack(base_action_space, FLAGS.chunk_size)
    replay_buffer = MemoryEfficientReplayBufferDataStore(
        env.observation_space,
        chunk_action_space,
        capacity=config.replay_buffer_capacity,
        image_keys=config.image_keys,
    )
    inserted = _load_demos(replay_buffer, demo_paths, base_action_space.shape[0])
    print_green(f"loaded {inserted} action chunks from {len(demo_paths)} files")
    if len(replay_buffer) == 0:
        raise ValueError("Flow-matching BC replay buffer is empty")

    wandb_logger = make_wandb_logger(
        project="hil-serl_flow_matching_bc",
        description=FLAGS.exp_name,
        debug=FLAGS.debug,
    )
    train(agent, replay_buffer, config, wandb_logger)


if __name__ == "__main__":
    app.run(main)
