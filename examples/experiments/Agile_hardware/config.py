import os, math
import jax
import numpy as np
import jax.numpy as jnp
import flax.linen as nn

from franka_env.envs.wrappers import (
    Quat2EulerWrapper,
    SpacemouseIntervention,
    MultiCameraBinaryRewardClassifierWrapper,
    MultiStageBinaryRewardClassifierWrapper,
)
from franka_env.envs.relative_env import RelativeFrame
from franka_env.envs.franka_env import DefaultEnvConfig
from serl_launcher.wrappers.serl_obs_wrappers import SERLObsWrapper
from serl_launcher.wrappers.chunking import ChunkingWrapper
from serl_launcher.networks.reward_classifier import load_classifier_func

from experiments.config import DefaultTrainingConfig
from experiments.Agile_hardware.wrapper import (
    AgileHardWareIsertEnv,
    GripperPenaltyWrapper,
)


class EnvConfig(DefaultEnvConfig):
    SERVER_URL: str = "http://127.0.0.2:5000/"
    REALSENSE_CAMERAS = {
        "wrist_1": {
            "serial_number": "323622271906",
            "dim": (640, 480),
            "exposure": 40000,
        },
        "wrist_2": {
            "serial_number": "419122271420",
            "dim": (640, 480),
            "exposure": 40000,
        },
        # "side_policy": {
        #     "serial_number": "323622273158",
        #     "dim": (640, 480),
        #     "exposure": 13000,
        # },
        "side_classifier": {
            "serial_number": "419122271420",
            "dim": (640, 480),
            "exposure": 40000,
        },
    }
    IMAGE_CROP = {
        "wrist_1": lambda img: img,
        "wrist_2": lambda img: img[:, 160:640],
        #   "side_policy": lambda img: img[130: 480, 200: 600],
        "side_classifier": lambda img: img[190:318, 310:438],
    }
    RESIDUAL_COEF = 1.0
    BASE_POLICY = "diffusion_policy"
    USE_YOLO_DATA_AUGMENTATION = False
    PROMPTS = ["white strip", "white charger", "white power"]
    YOLO_MODEL_PATH = "/home/dexforce/real-world-rl/yoloe-26x-seg.pt"

    YOLO_IGNORE_POLYGON_POINTS_WRIST_1 = [
        (41, 0),
        (44, 26),
        (60, 40),
        (61, 58),
        (66, 62),
        (66, 71),
        (70, 73),
        (75, 70),
        (83, 60),
        (84, 49),
        (95, 45),
        (105, 35),
        (114, 0),
    ]

    YOLO_IGNORE_POLYGON_POINTS_WRIST_2 = [
        (43, 0),
        (44, 17),
        (59, 30),
        (59, 46),
        (64, 52),
        (65, 62),
        (67, 63),
        (80, 50),
        (82, 36),
        (90, 34),
        (98, 27),
        (106, 0),
    ]
    TARGET_POSE = np.array([0.4681, 0.083, 0.0417, 0.765, -1.554, 1.26])
    RESET_POSE = np.array([0.555, -0.089, 0.163, 0.765, -1.554, 1.26])
    JOINT_RESET_POSE = np.array(
        [
            0.3793248965673861,
            0.8773893133209577,
            0.30348871684610096,
            1.4426133304471713,
            -0.8018883174099734,
            -2.3634808525557243,
            1.9569043886897797,
        ]
    )
    ACTION_SCALE = np.array([0.015, 0.1, 0])
    JOINT_RESET = True
    RANDOM_RESET = False
    DISPLAY_IMAGE = False
    RANDOM_XY_RANGE = 0.01
    RANDOM_RZ_RANGE = 0.01
    ABS_POSE_LIMIT_HIGH = RESET_POSE + np.array([0.05, 0.18, 0.06, 0.01, 0.01, 0.01])
    ABS_POSE_LIMIT_LOW = RESET_POSE - np.array([0.15, 0.05, 0.16, 0.01, 0.01, 0.01])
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
    MAX_EPISODE_LENGTH = 200


class TrainConfig(DefaultTrainingConfig):
    # image_keys = ["side_policy", "wrist_1", "wrist_2"]
    image_keys = ["wrist_1", "wrist_2"]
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
    background_randomization_ratio = 0.5

    def get_environment(
        self,
        fake_env=False,
        save_video=False,
        classifier=False,
        controller=None,
        stack_obs_num=1,
    ):
        env = AgileHardWareIsertEnv(
            fake_env=fake_env,
            save_video=save_video,
            config=EnvConfig(),
            controller=controller,
        )
        if not fake_env:
            env = SpacemouseIntervention(env)
        env = RelativeFrame(env)
        env = Quat2EulerWrapper(env)
        env = SERLObsWrapper(env, proprio_keys=self.proprio_keys)
        env = ChunkingWrapper(env, obs_horizon=stack_obs_num, act_exec_horizon=None)
        if classifier:
            classifier_1 = load_classifier_func(
                key=jax.random.PRNGKey(0),
                sample=env.observation_space.sample(),
                image_keys=self.classifier_keys,
                checkpoint_path="/home/dexforce/real-world-rl/examples/hardware_classifier_ckpt",
            )

            def reward_func_1(obs):
                temp = classifier_1(obs)
                return int(nn.sigmoid(temp)[0] > 0.7 or env.open_gripper)

            env = MultiCameraBinaryRewardClassifierWrapper(
                env, reward_func_1, **self.get_reward_wrapper_kwargs()
            )
        # env = GripperPenaltyWrapper(env, penalty=-0.02)
        return env
