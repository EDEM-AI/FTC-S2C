import argparse
import time

from serl_launcher.base_policy import POLICY_CONFIGS, create_base_policy


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--base_policy", choices=POLICY_CONFIGS, required=True)
    parser.add_argument("--base_policy_config")
    parser.add_argument("--exp_name", default="agile_hardware")
    parser.add_argument("--robot_name", default="ROBOT1")
    parser.add_argument("--eval_n_trajs", type=int, default=10)
    parser.add_argument("--save_video", action="store_true")
    args = parser.parse_args()
    policy = create_base_policy(args.base_policy, args.base_policy_config)

    from agile_control import SimpleRobotController
    from experiments.mappings import CONFIG_MAPPING
    from pgc_gripper.pgc_control import gripper_controller

    controller = SimpleRobotController(args.robot_name)
    controller.initialize_robot()
    env = CONFIG_MAPPING[args.exp_name]().get_environment(
        controller=controller, classifier=True, save_video=args.save_video
    )
    gripper_controller.connect()
    successes = 0
    for episode in range(args.eval_n_trajs):
        env.reset()
        while input("Input y to start execution: ").strip().lower() != "y":
            print("Waiting for input 'y'...")
        gripper_controller.close_gripper(close_position=0)
        time.sleep(5)
        obs, _ = env.reset(options={"move_to_reset": False})
        done = truncated = False
        while not (done or truncated):
            obs, reward, done, truncated, info = env.step(policy(obs)[:6])
        gripper_controller.open_gripper(open_position=1000)
        successes += int(info["succeed"])
        print(f"successes: {successes}/{episode + 1}")
    env.close()


if __name__ == "__main__":
    main()
