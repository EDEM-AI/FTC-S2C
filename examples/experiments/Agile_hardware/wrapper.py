from typing import OrderedDict
from franka_env.camera.rs_capture import RSCapture
from franka_env.camera.video_capture import VideoCapture
from franka_env.utils.rotations import euler_2_quat
import numpy as np
import os
import queue
import cv2
from typing import Dict
import copy
import gymnasium as gym
import time
from franka_env.envs.agile_env import AgileEnv
from franka_env.envs.franka_env import DefaultEnvConfig


class AgileHardWareIsertEnv(AgileEnv):
    def __init__(
        self,
        hz=10,
        fake_env=False,
        save_video=False,
        config: DefaultEnvConfig = None,
        set_load=False,
        controller=None,
    ):

        super().__init__(
            hz=hz,
            fake_env=fake_env,
            save_video=save_video,
            config=config,
            set_load=set_load,
            controller=controller,
        )

        self.temp_action_space = gym.spaces.Box(
            np.ones((6,), dtype=np.float32) * -1,
            np.ones((6,), dtype=np.float32),
        )

        self.observation_space = gym.spaces.Dict(
            {
                "state": gym.spaces.Dict(
                    {
                        "tcp_pose": gym.spaces.Box(
                            -np.inf, np.inf, shape=(7,)
                        ),  # xyz + quat
                        "tcp_vel": gym.spaces.Box(-np.inf, np.inf, shape=(6,)),
                        # "dof_pos": gym.spaces.Box(
                        #     -np.inf, np.inf, shape=(7,)
                        # ),
                        # "dof_vel": gym.spaces.Box(-np.inf, np.inf, shape=(7,)),
                        "tcp_force": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                        "tcp_torque": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                        "gripper_pose": gym.spaces.Box(0, 1, shape=(1,)),
                    }
                ),
                "images": gym.spaces.Dict(
                    {
                        key: gym.spaces.Box(0, 255, shape=(128, 128, 3), dtype=np.uint8)
                        for key in config.REALSENSE_CAMERAS
                    }
                ),
            }
        )

    def init_cameras(self, name_serial_dict=None):
        """Init both wrist cameras."""
        if self.cap is not None:  # close cameras if they are already open
            self.close_cameras()

        self.cap = OrderedDict()
        for cam_name, kwargs in name_serial_dict.items():
            if cam_name == "side_classifier":
                # self.cap["side_classifier"] = self.cap["side_policy"]
                self.cap["side_classifier"] = self.cap["wrist_2"]
            else:
                cap = VideoCapture(RSCapture(name=cam_name, **kwargs))
                self.cap[cam_name] = cap

    # def reset(self, joint_reset=False, **kwargs):
    #     self.human_correction = False
    #     self.human_intervention_steps = 0
    #     self.last_gripper_act = time.time()
    #     # requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)
    #     if self.save_video:
    #         self.save_video_recording()

    #     self.cycle_count += 1
    #     if self.joint_reset_cycle!=0 and self.cycle_count % self.joint_reset_cycle == 0:
    #         self.cycle_count = 0
    #         joint_reset = True

    #     target = copy.deepcopy(self.currpos)
    #     target[1] = self.config.TARGET_POSE[1] - 0.05
    #     self.interpolate_move(target, timeout=0.5)
    #     time.sleep(0.3)
    #     # self._recover()
    #     self.go_to_reset(joint_reset=joint_reset)
    #     # self._recover()
    #     self.curr_path_length = 0

    #     self._update_currpos()
    #     obs = self._get_obs()
    #     self.terminate = False
    #     return obs, {"succeed": False}


class GripperPenaltyWrapper(gym.Wrapper):
    def __init__(self, env, penalty=-0.05):
        super().__init__(env)
        assert env.action_space.shape == (7,)
        self.penalty = penalty
        self.last_gripper_pos = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.last_gripper_pos = obs["state"][0, 0]
        return obs, info

    # def step(self, action):
    #     """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
    #     observation, reward, terminated, truncated, info = self.env.step(action)
    #     if "intervene_action" in info:
    #         action = info["intervene_action"]

    #     if (action[-1] < -0.5 and self.last_gripper_pos > 0.9) or (
    #         action[-1] > 0.5 and self.last_gripper_pos < 0.9
    #     ):
    #         info["grasp_penalty"] = self.penalty
    #     else:
    #         info["grasp_penalty"] = 0.0

    #     self.last_gripper_pos = observation["state"][0, 0]
    #     return observation, reward, terminated, truncated, info

    def step(self, action):
        """Modifies the :attr:`env` :meth:`step` reward using :meth:`self.reward`."""
        observation, reward, terminated, truncated, info = self.env.step(action)
        if "intervene_action" in info:
            action = info["intervene_action"]

        # if (self.record_gripper_pos < 400) or (
        #     self.record_gripper_pos > 1100
        # ):
        #     info["grasp_penalty"] = self.penalty
        # else:
        #     info["grasp_penalty"] = 0.0

        # if reward > 0.5 and self.record_gripper_pos == 0.2:
        #     info["grasp_penalty"] = self.penalty
        # elif reward < 0.5 and self.record_gripper_pos == 0.7:
        #     info["grasp_penalty"] = self.penalty
        info["grasp_penalty"] = 0.0

        self.last_gripper_pos = observation["state"][0, 0]
        return observation, reward, terminated, truncated, info
