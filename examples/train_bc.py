#!/usr/bin/env python3

import glob
import time
import jax
import jax.numpy as jnp
import numpy as np
import tqdm
from absl import app, flags
from flax.training import checkpoints
import os

import pickle as pkl
from gymnasium.wrappers.record_episode_statistics import RecordEpisodeStatistics

from serl_launcher.agents.continuous.bc import BCAgent
from scipy.spatial.transform import Rotation
from serl_launcher.utils.launcher import (
    make_bc_agent,
    make_trainer_config,
    make_wandb_logger,
)
from serl_launcher.data.data_store import MemoryEfficientReplayBufferDataStore

from experiments.mappings import CONFIG_MAPPING
from experiments.config import DefaultTrainingConfig
from agile_control import SimpleRobotController

FLAGS = flags.FLAGS
flags.DEFINE_string("robot_name", "ROBOT1", "choose ROBOT1(left) or ROBOT2(right)")
flags.DEFINE_string(
    "exp_name", "agile_hardware", "Name of experiment corresponding to folder."
)
flags.DEFINE_integer("seed", 42, "Random seed.")
flags.DEFINE_string("ip", "localhost", "IP address of the learner.")
flags.DEFINE_string(
    "bc_checkpoint_path",
    "/home/dexforce/real-world-rl/examples/hardware_checkpoints_ftc",
    "Path to save checkpoints.",
)
flags.DEFINE_integer("eval_n_trajs", 0, "Number of trajectories to evaluate.")
flags.DEFINE_integer("train_steps", 20000, "Number of pretraining steps.")
flags.DEFINE_bool("save_video", False, "Save video of the evaluation.")


flags.DEFINE_boolean(
    "debug", False, "Debug mode."
)  # debug mode will disable wandb logging


devices = jax.local_devices()
num_devices = len(devices)
sharding = jax.sharding.PositionalSharding(devices)


def print_green(x):
    return print("\033[92m {}\033[00m".format(x))


def print_yellow(x):
    return print("\033[93m {}\033[00m".format(x))


def eval(
    env,
    bc_agent: BCAgent,
    sampling_rng,
):
    """
    This is the actor loop, which runs when "--actor" is set to True.
    """
    success_counter = 0

    time_list = []

    for episode in range(FLAGS.eval_n_trajs):
        obs, _ = env.reset()
        done = False
        start_time = time.time()
        # print(jax.debug.print("Observation: {obs}", obs=obs))

        while not done:
            rng, key = jax.random.split(sampling_rng)

            actions = bc_agent.sample_actions(observations=obs, seed=key)
            # print(jax.debug.print("Action: {actions}", actions=actions))
            actions = np.asarray(jax.device_get(actions))
            # actions = np.append(actions, 0.0)
            # print(actions.shape)
            next_obs, reward, done, truncated, info = env.step(actions)
            obs = next_obs
            if done > 0:
                if reward:
                    dt = time.time() - start_time
                    time_list.append(dt)
                    # print(dt)
                success_counter += 1
                print(reward)
                print(f"{success_counter}/{episode + 1}")

    print(f"success rate: {success_counter / FLAGS.eval_n_trajs}")
    # print(f"average time: {np.mean(time_list)}")


##############################################################################


def train(
    bc_agent: BCAgent,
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

    # Pretrain BC policy to get started
    for step in tqdm.tqdm(
        range(FLAGS.train_steps),
        dynamic_ncols=True,
        desc="bc_pretraining",
    ):
        batch = next(bc_replay_iterator)
        bc_agent, bc_update_info = bc_agent.update(batch)
        if step % config.log_period == 0 and wandb_logger:
            wandb_logger.log({"bc": bc_update_info}, step=step)
        if step > FLAGS.train_steps - 100 and step % 10 == 0:
            checkpoints.save_checkpoint(
                os.path.abspath(FLAGS.bc_checkpoint_path),
                bc_agent.state,
                step=step,
                keep=5,
            )
    print_green("bc pretraining done and saved checkpoint")


##############################################################################


def init(robot_name):
    controller = SimpleRobotController(robot_name)
    controller.initialize_robot()
    time.sleep(1)
    return controller


def main(_):
    global config
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    assert config.batch_size % num_devices == 0
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    eval_mode = FLAGS.eval_n_trajs > 0
    if eval_mode:
        controller = init(FLAGS.robot_name)
        env = config.get_environment(
            fake_env=not eval_mode,
            save_video=FLAGS.save_video,
            classifier=True,
            controller=controller,
        )
    else:
        env = config.get_environment(
            fake_env=not eval_mode,
            save_video=FLAGS.save_video,
            classifier=True,
            controller=None,
        )
    env = RecordEpisodeStatistics(env)

    bc_agent: BCAgent = make_bc_agent(
        seed=FLAGS.seed,
        sample_obs=env.observation_space.sample(),
        sample_action=env.action_space.sample(),
        image_keys=config.image_keys,
        encoder_type=config.encoder_type,
    )

    state_before = bc_agent.state

    def print_all_params(params, prefix=""):
        if isinstance(params, dict):
            for key, value in params.items():
                new_prefix = f"{prefix}.{key}" if prefix else key
                print_all_params(value, new_prefix)
        elif hasattr(params, "shape"):
            print(f"{prefix}: {params.shape}")

    print_all_params(state_before.params)

    # replicate agent across devices
    # need the jnp.array to avoid a bug where device_put doesn't recognize primitives
    bc_agent: BCAgent = jax.device_put(
        jax.tree_map(jnp.array, bc_agent), sharding.replicate()
    )

    if not eval_mode:
        assert not os.path.isdir(
            os.path.join(FLAGS.bc_checkpoint_path, f"checkpoint_{FLAGS.train_steps}")
        )

        bc_replay_buffer = MemoryEfficientReplayBufferDataStore(
            env.observation_space,
            env.temp_action_space,
            capacity=config.replay_buffer_capacity,
            image_keys=config.image_keys,
        )

        # set up wandb and logging
        wandb_logger = make_wandb_logger(
            project="hil-serl_bc",
            description=FLAGS.exp_name,
            debug=FLAGS.debug,
        )
        os.chdir("/home/dexforce/real-world-rl/datasets/")
        demo_path = glob.glob(
            os.path.join(
                os.getcwd(),
                "hardware_insert_task/success_data",
                "combined_transitions_1_45.pkl",
            )
        )
        assert demo_path is not []

        for path in demo_path:

            with open(path, "rb") as f:
                transitions = pkl.load(f)
                print(len(transitions))
                for trans in transitions:
                    trans["observations"]["side_classifier"] = trans["observations"][
                        "images"
                    ]["side_classifier"]
                    # trans['observations']['side_policy'] = trans['observations']['images']['side_policy']
                    trans["observations"]["wrist_1"] = trans["observations"]["images"][
                        "wrist_1"
                    ]
                    trans["observations"]["wrist_2"] = trans["observations"]["images"][
                        "wrist_2"
                    ]
                    trans["actions"] = trans["residual_actions"][:6]

                    del trans["observations"]["images"]
                    del trans["observations"]["state"]["gripper_pose"]

                    # temp = np.concatenate([trans['observations']['state']['tcp_pose'], trans['observations']['state']['tcp_vel'], trans['observations']['state']['dof_pos'], trans['observations']['state']['dof_vel']], axis=1)
                    temp = np.concatenate(
                        [
                            trans["observations"]["state"]["tcp_pose"],
                            trans["observations"]["state"]["tcp_vel"],
                            trans["observations"]["state"]["dof_pos"],
                            trans["observations"]["state"]["tcp_force"],
                            trans["observations"]["state"]["tcp_torque"],
                        ],
                        axis=1,
                    )
                    trans["observations"]["state"] = temp

                    trans["next_observations"]["side_classifier"] = trans[
                        "next_observations"
                    ]["images"]["side_classifier"]
                    # trans['next_observations']['side_policy'] = trans['next_observations']['images']['side_policy']
                    trans["next_observations"]["wrist_1"] = trans["next_observations"][
                        "images"
                    ]["wrist_1"]
                    trans["next_observations"]["wrist_2"] = trans["next_observations"][
                        "images"
                    ]["wrist_2"]

                    del trans["next_observations"]["images"]
                    del trans["next_observations"]["state"]["gripper_pose"]
                    del trans["base_actions"]
                    del trans["residual_actions"]
                    # temp = np.concatenate([trans['next_observations']['state']['tcp_pose'], trans['next_observations']['state']['tcp_vel'], trans['next_observations']['state']['dof_pos'], trans['next_observations']['state']['dof_vel']], axis=1)
                    temp = np.concatenate(
                        [
                            trans["next_observations"]["state"]["tcp_pose"],
                            trans["next_observations"]["state"]["tcp_vel"],
                            trans["next_observations"]["state"]["dof_pos"],
                            trans["next_observations"]["state"]["tcp_force"],
                            trans["next_observations"]["state"]["tcp_torque"],
                        ],
                        axis=1,
                    )
                    trans["next_observations"]["state"] = temp
                    if np.linalg.norm(trans["actions"]) > 0.0:
                        bc_replay_buffer.insert(trans)
        print(f"bc replay buffer size: {len(bc_replay_buffer)}")

        # learner loop
        print_green("starting learner loop")
        train(
            bc_agent=bc_agent,
            bc_replay_buffer=bc_replay_buffer,
            wandb_logger=wandb_logger,
            config=config,
        )

    else:
        rng = jax.random.PRNGKey(FLAGS.seed)
        sampling_rng = jax.device_put(rng, sharding.replicate())
        bc_ckpt = checkpoints.restore_checkpoint(
            FLAGS.bc_checkpoint_path,
            bc_agent.state,
        )
        state_before = bc_agent.state
        if hasattr(state_before, "params") and hasattr(bc_ckpt, "params"):

            params_changed = not jax.tree_util.tree_all(
                jax.tree_map(
                    lambda x, y: jnp.allclose(x, y, atol=1e-6),
                    state_before.params,
                    bc_ckpt.params,
                )
            )
        else:
            params_changed = bc_ckpt != state_before

        if params_changed:
            print_green("load successfully")
        else:
            print_yellow("load failed")

        state_before = bc_agent.state

        def print_all_params(params, prefix=""):
            if isinstance(params, dict):
                for key, value in params.items():
                    new_prefix = f"{prefix}.{key}" if prefix else key
                    print_all_params(value, new_prefix)
            elif hasattr(params, "shape"):
                print(f"{prefix}: {params.shape}")

        print_all_params(state_before.params)

        bc_agent = bc_agent.replace(state=bc_ckpt)

        print_green("starting actor loop")
        eval(
            env=env,
            bc_agent=bc_agent,
            sampling_rng=sampling_rng,
        )


if __name__ == "__main__":
    app.run(main)
