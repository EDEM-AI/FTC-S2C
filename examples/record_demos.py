from pathlib import Path
from tqdm import tqdm
import numpy as np
import copy
import pickle as pkl
import datetime
from absl import app, flags
import time

from experiments.mappings import CONFIG_MAPPING
from agile_control import SimpleRobotController
from pgc_gripper.pgc_control import gripper_controller

FLAGS = flags.FLAGS
flags.DEFINE_string("robot_name", "ROBOT2", "choose ROBOT1(left) or ROBOT2(right)")
flags.DEFINE_string(
    "exp_name", "agile_hardware", "Name of experiment corresponding to folder."
)
flags.DEFINE_integer("successes_needed", 39, "Number of successful demos to collect.")
flags.DEFINE_string(
    "output_dir", str(Path(__file__).resolve().parents[1] / "datasets/hardware_insert_task2"),
    "Directory for recorded demonstrations.",
)


def init(robot_name):
    controller = SimpleRobotController(robot_name)
    controller.initialize_robot()
    time.sleep(1)
    return controller


def main(_):
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    controller = init(FLAGS.robot_name)
    env = config.get_environment(
        fake_env=False, save_video=False, classifier=True, controller=controller
    )
    gripper_controller.connect()
    gripper_controller.set_gripper_parameters(force=90, speed=100)
    transitions = []
    success_count = 0
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)
    trajectory = []
    returns = 0

    while success_count < success_needed:
        if not trajectory:
            env.reset()
            while input("Input y to start execution: ").strip().lower() != "y":
                print("Waiting for input 'y'...")
            gripper_controller.close_gripper(close_position=0)
            time.sleep(5)
            obs, _ = env.reset(options={"move_to_reset": False})

        actions = np.zeros(env.action_space.shape, dtype=np.float32)
        next_obs, rew, done, truncated, info = env.step(actions)
        done = done or truncated
        returns += rew
        if "intervene_action" in info:
            actions = info["intervene_action"]
        transition = copy.deepcopy(
            dict(
                observations=obs,
                actions=actions,
                next_observations=next_obs,
                rewards=rew,
                masks=1.0 - done,
                dones=done,
                infos=info,
            )
        )
        trajectory.append(transition)

        pbar.set_description(f"Return: {returns}")

        obs = next_obs
        if done:
            if info["succeed"]:
                for transition in trajectory:
                    transitions.append(copy.deepcopy(transition))
                success_count += 1
                pbar.update(1)
            gripper_controller.open_gripper(open_position=1000)
            trajectory = []
            returns = 0

    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    output_dir = Path(FLAGS.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    file_name = output_dir / f"{FLAGS.exp_name}_data_{success_needed}_demos_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(transitions, f)
        print(f"saved {success_needed} demos to {file_name}")


if __name__ == "__main__":
    app.run(main)
