import copy
import os
from tqdm import tqdm
import numpy as np
import pickle as pkl
import datetime, time
from absl import app, flags
from pynput import keyboard

from agile_control import SimpleRobotController
from pgc_gripper.pgc_control import gripper_controller
from experiments.mappings import CONFIG_MAPPING

FLAGS = flags.FLAGS
flags.DEFINE_string("robot_name", "ROBOT2", "choose ROBOT1(left) or ROBOT2(right)")
flags.DEFINE_string(
    "exp_name", "agile_hardware", "Name of experiment corresponding to folder."
)
flags.DEFINE_integer(
    "successes_needed", 200, "Number of successful transistions to collect."
)


def init(robot_name):
    controller = SimpleRobotController(robot_name)
    controller.initialize_robot()
    time.sleep(1)
    return controller


success_key = False


def on_press(key):
    global success_key
    try:
        if str(key) == "Key.space":
            success_key = True
    except AttributeError:
        pass


def main(_):
    global success_key
    listener = keyboard.Listener(on_press=on_press)
    listener.start()
    assert FLAGS.exp_name in CONFIG_MAPPING, "Experiment folder not found."
    config = CONFIG_MAPPING[FLAGS.exp_name]()
    controller = init(FLAGS.robot_name)
    env = config.get_environment(
        fake_env=False, save_video=False, classifier=False, controller=controller
    )
    gripper_controller.connect()
    gripper_controller.set_gripper_parameters(force=90, speed=100)
    obs, info = env.reset()
    while input("Input y to start execution: ").strip().lower() != "y":
        print("Waiting for input 'y'...")
    gripper_controller.close_gripper(close_position=0)
    time.sleep(5)

    obs, _ = env.reset()
    successes = []
    failures = []
    success_needed = FLAGS.successes_needed
    pbar = tqdm(total=success_needed)

    while len(successes) < success_needed:
        actions = np.zeros(env.action_space.sample().shape)
        next_obs, rew, done, truncated, info = env.step(actions)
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
            )
        )
        obs = next_obs
        if success_key:
            successes.append(transition)
            pbar.update(1)
            success_key = False
        else:
            failures.append(transition)

        if done or truncated:
            gripper_controller.open_gripper(open_position=1000)
            obs, _ = env.reset()
            while input("Input y to start execution: ").strip().lower() != "y":
                print("Waiting for input 'y'...")
            gripper_controller.close_gripper(close_position=0)
            time.sleep(5)

    if not os.path.exists("./classifier_data"):
        os.makedirs("./classifier_data")
    uuid = datetime.datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
    file_name = (
        f"./classifier_data/{FLAGS.exp_name}_{success_needed}_success_images_{uuid}.pkl"
    )
    with open(file_name, "wb") as f:
        pkl.dump(successes, f)
        print(f"saved {success_needed} successful transitions to {file_name}")

    file_name = f"./classifier_data/{FLAGS.exp_name}_failure_images_{uuid}.pkl"
    with open(file_name, "wb") as f:
        pkl.dump(failures, f)
        print(f"saved {len(failures)} failure transitions to {file_name}")


if __name__ == "__main__":
    app.run(main)
