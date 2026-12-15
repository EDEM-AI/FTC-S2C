import sys
import asyncio
import numpy as np
import time
from typing import Dict, Tuple
import json
import logging

sys.path.append("../")
# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from serl_robot_infra.franka_env.envs.agile_env import AgileEnv
from serl_robot_infra.franka_env.envs.teleoperation_env import TeleoperationEnv
from serl_robot_infra.franka_env.envs.franka_env import DefaultEnvConfig
from agile_control import SimpleRobotController
from absl import app, flags

FLAGS = flags.FLAGS
flags.DEFINE_string("robot_name", "ROBOT1", "choose ROBOT1(left) or ROBOT2(right)")


class EnvConfig(DefaultEnvConfig):
    SERVER_URL: str = "http://127.0.0.2:5000/"
    REALSENSE_CAMERAS = {  # remember to change the serial numbers
        "wrist_1": {
            "serial_number": "323622273232",
            "dim": (640, 480),
            "exposure": 10500,
        },
        "wrist_2": {
            "serial_number": "323622270623",
            "dim": (640, 480),
            "exposure": 10500,
        },
        "side_policy": {
            "serial_number": "130322272756",
            "dim": (640, 480),
            "exposure": 13000,
        },
        "side_classifier": {
            "serial_number": "130322272756",
            "dim": (640, 480),
            "exposure": 13000,
        },
    }
    IMAGE_CROP = {
        "wrist_1": lambda img: img[50:-200, 200:-200],
        "wrist_2": lambda img: img[:-200, 200:-200],
        "side_policy": lambda img: img[250:500, 350:650],
        "side_classifier": lambda img: img[270:398, 500:628],
        # "side_classifier": lambda img: img
    }
    TARGET_POSE = np.array([0.190, 0.109, -0.05, -0.007, -0.013, -0.06])
    RESET_POSE = np.array([0.281, 0.1977, 0.106, -0.10, -0.0037, -0.074])
    ACTION_SCALE = np.array([0.01, 0.06, 1])
    RANDOM_RESET = True
    DISPLAY_IMAGE = True
    RANDOM_XY_RANGE = 0.01
    RANDOM_RZ_RANGE = 0.05
    ABS_POSE_LIMIT_HIGH = TARGET_POSE + np.array([0.1, 0.1, 0.18, 0.11, 0.02, 0.02])
    ABS_POSE_LIMIT_LOW = TARGET_POSE - np.array([0.05, 0.05, 0.02, 0.01, 0.02, 0.02])
    COMPLIANCE_PARAM = {
        "translational_stiffness": 2000,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0,
        "translational_clip_x": 0.006,
        "translational_clip_y": 0.0059,
        "translational_clip_z": 0.0035,
        "translational_clip_neg_x": 0.005,
        "translational_clip_neg_y": 0.005,
        "translational_clip_neg_z": 0.0035,
        "rotational_clip_x": 0.02,
        "rotational_clip_y": 0.02,
        "rotational_clip_z": 0.015,
        "rotational_clip_neg_x": 0.02,
        "rotational_clip_neg_y": 0.02,
        "rotational_clip_neg_z": 0.015,
        "rotational_Ki": 0,
    }
    PRECISION_PARAM = {
        "translational_stiffness": 2000,
        "translational_damping": 89,
        "rotational_stiffness": 150,
        "rotational_damping": 7,
        "translational_Ki": 0.0,
        "translational_clip_x": 0.01,
        "translational_clip_y": 0.01,
        "translational_clip_z": 0.01,
        "translational_clip_neg_x": 0.01,
        "translational_clip_neg_y": 0.01,
        "translational_clip_neg_z": 0.01,
        "rotational_clip_x": 0.03,
        "rotational_clip_y": 0.03,
        "rotational_clip_z": 0.03,
        "rotational_clip_neg_x": 0.03,
        "rotational_clip_neg_y": 0.03,
        "rotational_clip_neg_z": 0.03,
        "rotational_Ki": 0.0,
    }
    MAX_EPISODE_LENGTH = 120


def init():
    controller = SimpleRobotController(FLAGS.robot_name)
    controller.initialize_robot()
    time.sleep(3)
    return controller


def main():
    controller = init()
    config = EnvConfig()
    env = TeleoperationEnv(
        hz=10,
        fake_env=True,
        save_video=False,
        config=config,
        set_load=False,
        controller=controller,
    )
    test_positions = [
        np.array([0.2171, 0.1165, -0.05513, -0.03, -0.014, -1.6122]),  # 位置1
        np.array([0.281, 0.155, 0.130, 0.012, -0.0073, -1.6313]),  # 位置2
    ]

    print(env._get_tcp_pos())
    # for i in test_positions:
    # # test_positions = np.array([0.1, 0.2, 0.25, 0.5, 0, 0])
    #     await env._send_pos_command(i)


if __name__ == "__main__":
    main()
