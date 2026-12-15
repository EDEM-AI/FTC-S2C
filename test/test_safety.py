import sys
import asyncio
import numpy as np
import time
from typing import Dict, Tuple
import json
import logging
from scipy.spatial.transform import Rotation

sys.path.append("../")
# 配置日志
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

from serl_robot_infra.franka_env.envs.agile_env import AgileEnv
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
    RESET_POSE = np.array([0.261, 0.1777, 0.106, -0.10, -0.0037, -0.074])
    ACTION_SCALE = np.array([0.01, 0.01, 1])
    RANDOM_RESET = True
    DISPLAY_IMAGE = True
    RANDOM_XY_RANGE = 0.01
    RANDOM_RZ_RANGE = 0.05
    ABS_POSE_LIMIT_HIGH = TARGET_POSE + np.array([0.08, 0.08, 0.17, 0.11, 0.02, 0.02])
    ABS_POSE_LIMIT_LOW = TARGET_POSE - np.array([0.05, 0.05, 0.005, 0.01, 0.02, 0.02])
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
    env = AgileEnv(
        hz=10,
        fake_env=False,
        save_video=False,
        config=config,
        set_load=False,
        controller=controller,
    )
    test_position = np.array([0.03, 0.03, -0.08, 0.2, 0.23, 0.3])
    position = test_position[:3]
    euler_angles = test_position[3:]

    rotation = Rotation.from_euler("xyz", euler_angles)
    quaternion_xyzw = rotation.as_quat()  # [x, y, z, w] 格式
    test_position = np.concatenate([position, quaternion_xyzw])
    test_position = env.clip_safety_box(test_position)
    print(test_position)
    env._send_pos_command(test_position)
    # time.sleep(3)
    ood_point = env._get_tcp_pos()
    print("low_bound:", env.xyz_bounding_box.low)
    print("high_bound:", env.xyz_bounding_box.high)


if __name__ == "__main__":
    main()
