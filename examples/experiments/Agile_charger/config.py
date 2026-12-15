import os, math
import jax
import numpy as np
import jax.numpy as jnp
import flax.linen as nn

from franka_env.envs.wrappers import (
    Quat2EulerWrapper,
    SpacemouseIntervention,
    MultiCameraBinaryRewardClassifierWrapper,
)
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.franka_env import DefaultEnvConfig
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig
from experiments.Agile_charger.wrapper import AgileChargerEnv, GripperPenaltyWrapper


class EnvConfig(DefaultEnvConfig):
    SERVER_URL: str = "http://127.0.0.2:5000/"
    # SERVER_URL: str = "http://192.168.3.77:3333/"
    REALSENSE_CAMERAS = {
        "wrist_1": {
            "serial_number": "323622271906",
            "dim": (640, 480),
            "exposure": 10500,
        },
        "wrist_2": {
            "serial_number": "419122271420",
            "dim": (640, 480),
            "exposure": 10500,
        },
        # "side_policy": {
        #     "serial_number": "323622273158",
        #     "dim": (640, 480),
        #     "exposure": 13000,
        # },
        "side_classifier": {
            "serial_number": "323622271906",
            "dim": (640, 480),
            "exposure": 13000,
        },
    }
    IMAGE_CROP = {
        "wrist_1": lambda img: img,
        "wrist_2": lambda img: img,
        #   "side_policy": lambda img: img[130: 480, 200: 600],
        "side_classifier": lambda img: img[200:328, 260:388],
    }
    RESIDUAL_COEF = 0.5
    BASE_POLICY = "act"
    USE_YOLO_DATA_AUGMENTATION = False
    PROMPTS = ["white strip", "white charger", "white power"]
    YOLO_MODEL_PATH = "/home/dexforce/real-world-rl/yoloe-26x-seg.pt"
    # YOLO_IGNORE_POLYGON_POINTS_WRIST_2 = [
    #     (44, 0),
    #     (46, 18),
    #     (56, 28),
    #     (58, 70),
    #     (68, 80),
    #     (84, 62),
    #     (90, 34),
    #     (100, 26),
    #     (107, 0),
    # ]

    YOLO_IGNORE_POLYGON_POINTS_WRIST_1 = [
        (41, 0),
        (44, 25),
        (55, 37),
        (48, 45),
        (53, 83),
        (63, 93),
        (81, 75),
        (87, 64),
        (91, 47),
        (103, 38),
        (114, 0),
    ]
    # TARGET_POSE = np.array([0.13, 0.2, 0.5, 0.0, 0.0, -1.57])
    # RESET_POSE = np.array([0.13, 0.2, 0.5, 0.0, 0.0, -1.57])
    # ACTION_SCALE = np.array([0.015, 0.1, 0])
    # RANDOM_RESET = True
    # DISPLAY_IMAGE = False
    # RANDOM_XY_RANGE = 0.05
    # RANDOM_RZ_RANGE = 0.5
    # ABS_POSE_LIMIT_HIGH = RESET_POSE + np.array([0.08, 0.08, 0.01, 0.01, 0.01, 0.785])
    # ABS_POSE_LIMIT_LOW = RESET_POSE - np.array([0.08, 0.07, 0.24, 0.01, 0.01, 0.785])
    TARGET_POSE = np.array([0.5465, 0.3560, 0.1047, 0.0, 0.0, 1.97])
    RESET_POSE = np.array([0.56, 0.34, 0.3, 0.0, 0.0, 1.97])
    ACTION_SCALE = np.array([0.015, 0.1, 0])
    JOINT_RESET_POSE = None
    JOINT_RESET = False
    RANDOM_RESET = True
    DISPLAY_IMAGE = True
    RANDOM_XY_RANGE = 0.05
    RANDOM_RZ_RANGE = 0.5
    ABS_POSE_LIMIT_HIGH = RESET_POSE + np.array([0.15, 0.15, 0.01, 0.01, 0.01, 0.785])
    ABS_POSE_LIMIT_LOW = RESET_POSE - np.array([0.15, 0.15, 0.25, 0.01, 0.01, 0.785])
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
    MAX_EPISODE_LENGTH = 150


class TrainConfig(DefaultTrainingConfig):
    # image_keys = ["side_policy", "wrist_1", "wrist_2"]
    image_keys = ["wrist_1"]
    classifier_keys = ["side_classifier"]
    proprio_keys = ["gripper_pose", "tcp_pose", "tcp_vel", "tcp_force", "tcp_torque"]
    checkpoint_period = 2000
    cta_ratio = 2
    random_steps = 0
    discount = 0.98
    buffer_period = 1000
    encoder_type = "resnet-pretrained"
    setup_mode = "residual-single-arm-fixed-gripper"
    # setup_mode = "single-arm-fixed-gripper"
    task_desc = "Insert the white charging head into the socket."
    octo_path = "/home/dexforce/real-world-rl/octo_model"
    reward_neg = -0.05
    background_randomization_ratio = 0.8

    def get_environment(
        self,
        fake_env=False,
        save_video=False,
        classifier=False,
        controller=None,
        stack_obs_num=1,
    ):
        env = AgileChargerEnv(
            fake_env=fake_env,
            save_video=save_video,
            config=EnvConfig(),
            controller=controller,
        )
        if not fake_env:
            env = SpacemouseIntervention(env)
        # env = RelativeFrame(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=stack_obs_num, act_exec_horizon=None)
        if classifier:
            classifier = load_classifier_func(
                key=jax.random.PRNGKey(0),
                sample=env.observation_space.sample(),
                image_keys=self.classifier_keys,
                checkpoint_path="/home/dexforce/real-world-rl/examples/charger_classifier_ckpt/",
            )

            def reward_func(obs):
                # sigmoid = lambda x: 1 / (1 + jnp.exp(-x))
                temp = classifier(obs)
                # return int(sigmoid(classifier(obs)) > 0.7 and obs["state"][0, 0] > 0.4)
                # if isinstance(temp, jax.Array):
                #     result = temp
                return int(nn.sigmoid(temp)[0] > 0.7 and env.currpos[2] < 0.075)

            env = MultiCameraBinaryRewardClassifierWrapper(
                env, reward_func, **self.get_reward_wrapper_kwargs()
            )
        # env = GripperPenaltyWrapper(env, penalty=-0.02)
        return env
