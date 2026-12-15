"""Gym Interface for agile robot arm"""

import os

import jax
import numpy as np
import gymnasium as gym
import cv2
import copy
from scipy.spatial.transform import Rotation
import time
import requests
import queue
import threading
from datetime import datetime
from collections import OrderedDict
from typing import Dict
import json
import math
import pyrealsense2 as rs

from franka_env.camera.video_capture import VideoCapture
from franka_env.camera.rs_capture import RSCapture
from franka_env.utils.rotations import euler_2_quat, quat_2_euler
from franka_env.envs.franka_env import FrankaEnv
from franka_env.envs.franka_env import DefaultEnvConfig
from pgc_gripper.pgc_control import gripper_controller
from serl_launcher.utils.yoloe_data_augmentation import (
    DEFAULT_GRIPPER_POLYGON_REFERENCE_SIZE,
    augment_yoloe_black_chroma_key_texture,
    make_scaled_polygon_mask,
)


class AgileEnv(FrankaEnv):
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

        self._update_currpos()
        self.human_correction = False
        self.human_intervention_steps = 0
        self.curr_gripper_pos = 0.0
        self.USE_YOLO_DATA_AUGMENTATION = config.USE_YOLO_DATA_AUGMENTATION
        if self.USE_YOLO_DATA_AUGMENTATION:
            self.yolo_ignore_polygons = {
                "wrist_1": getattr(config, "YOLO_IGNORE_POLYGON_POINTS_WRIST_1", None),
                "wrist_2": getattr(config, "YOLO_IGNORE_POLYGON_POINTS_WRIST_2", None),
            }
            self.yolo_ignore_polygon_reference_size = getattr(
                config,
                "YOLO_IGNORE_POLYGON_REFERENCE_SIZE",
                DEFAULT_GRIPPER_POLYGON_REFERENCE_SIZE,
            )
            self.yolo_aug_rng = jax.random.PRNGKey(time.time_ns() % (2**31 - 1))

        self.action_space = gym.spaces.Box(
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
                        "gripper_pose": gym.spaces.Box(0, 1, shape=(1,)),
                        "tcp_force": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                        "tcp_torque": gym.spaces.Box(-np.inf, np.inf, shape=(3,)),
                    }
                ),
                "images": gym.spaces.Dict(
                    {
                        key: gym.spaces.Box(0, 255, shape=(256, 256, 3), dtype=np.uint8)
                        for key in config.REALSENSE_CAMERAS
                    }
                ),
            }
        )

        if self.USE_YOLO_DATA_AUGMENTATION:
            from ultralytics import YOLOE

            self.yolo_model = YOLOE(self.config.YOLO_MODEL_PATH)
            self.yolo_model.eval()
            self.yolo_model.set_classes(self.config.PROMPTS)
            self.background_randomization_ratio = getattr(
                self.config,
                "background_randomization_ratio",
                0.5,
            )

        print("Initialized agile robot")

    def clip_safety_box(self, pose: np.ndarray) -> np.ndarray:
        """Clip the pose to be within the safety box."""
        pose[:3] = np.clip(
            pose[:3], self.xyz_bounding_box.low, self.xyz_bounding_box.high
        )
        euler = Rotation.from_quat(pose[3:]).as_euler("xyz")

        # Clip first euler angle separately due to discontinuity from pi to -pi
        sign = np.sign(euler[0])
        euler[0] = sign * (
            np.clip(
                np.abs(euler[0]),
                self.rpy_bounding_box.low[0],
                self.rpy_bounding_box.high[0],
            )
        )
        euler[0] = np.clip(
            euler[0], self.rpy_bounding_box.low[0], self.rpy_bounding_box.high[0]
        )

        euler[1:] = np.clip(
            euler[1:], self.rpy_bounding_box.low[1:], self.rpy_bounding_box.high[1:]
        )
        pose[3:] = Rotation.from_euler("xyz", euler).as_quat()

        return pose

    def check_safety(self, pose: np.ndarray) -> bool:
        """Check if the pose is within the safety box."""
        if pose[0] >= 10 or pose[1] >= 10 or pose[2] >= 10:
            pose[:3] = pose[:3] / 1000
        within_bounds = np.all(
            (pose[:3] >= self.xyz_bounding_box.low)
            & (pose[:3] <= self.xyz_bounding_box.high)
        )
        return within_bounds

    def step(self, action: np.ndarray, replaced: bool = False) -> tuple:
        """standard gym step function."""
        start_time = time.time()
        # print('before action', action)
        action = np.clip(action, self.action_space.low, self.action_space.high)
        # print('after action', action)

        if replaced and not self.human_correction:
            self.human_intervention_steps = 3
            self.human_correction = True

        if self.human_correction and replaced:
            xyz_delta = action[:3]
            self.nextpos = self.currpos.copy()
            self.nextpos[:3] = self.nextpos[:3] + xyz_delta * self.action_scale[0]

            self.nextpos[3:] = (
                Rotation.from_euler("xyz", action[3:6] * self.action_scale[1])
                * Rotation.from_quat(self.currpos[3:])
            ).as_quat()
            # gripper_action = action[6] * self.action_scale[2]

            self.human_intervention_steps -= 1

            if self.human_intervention_steps <= 0:
                self.human_correction = False

        elif self.human_correction and not replaced:
            xyz_delta = action[:3]
            self.nextpos = self.currpos.copy()
            # gripper_action = action[6] * self.action_scale[2]

            self.human_intervention_steps -= 1

            if self.human_intervention_steps <= 0:
                self.human_correction = False

        else:
            xyz_delta = action[:3]
            print("delta_action scale value", xyz_delta * self.action_scale[0])
            self.nextpos = self.currpos.copy()
            self.nextpos[:3] = self.currpos[:3] + xyz_delta * self.action_scale[0]

            self.nextpos[3:] = (
                Rotation.from_euler("xyz", action[3:6] * self.action_scale[1])
                * Rotation.from_quat(self.currpos[3:])
            ).as_quat()
            # gripper_action = action[6] * self.action_scale[2]

        # self._send_gripper_command(gripper_action)
        self._send_pos_command(self.clip_safety_box(self.nextpos))
        executed_action = action
        self.curr_path_length += 1
        dt = time.time() - start_time
        time.sleep(max(0, (1.0 / (self.hz)) - dt))

        self._update_currpos()
        ob = self._get_obs()
        reward = self.compute_reward(ob)
        done = (
            self.curr_path_length >= self.max_episode_length or reward or self.terminate
        )
        return (
            ob,
            int(reward),
            done,
            False,
            {"succeed": reward, "executed_action": executed_action},
        )

    def compute_reward(self, obs) -> bool:
        current_pose = obs["state"]["tcp_pose"]
        # convert from quat to euler first
        current_rot = Rotation.from_quat(current_pose[3:]).as_matrix()
        target_rot = Rotation.from_euler("xyz", self._TARGET_POSE[3:]).as_matrix()
        diff_rot = current_rot.T @ target_rot
        diff_euler = Rotation.from_matrix(diff_rot).as_euler("xyz")
        delta = np.abs(
            np.hstack([current_pose[:3] - self._TARGET_POSE[:3], diff_euler])
        )
        # print(f"Delta: {delta}")
        if np.all(delta < self._REWARD_THRESHOLD):
            return True
        else:
            # print(f'Goal not reached, the difference is {delta}, the desired threshold is {self._REWARD_THRESHOLD}')
            return False

    def get_im(self) -> Dict[str, np.ndarray]:
        """Get images from the realsense cameras."""
        images = {}
        display_images = {}
        full_res_images = {}  # New dictionary to store full resolution cropped images
        for key, cap in self.cap.items():
            try:
                rgb = cap.read()
                cropped_rgb = (
                    self.config.IMAGE_CROP[key](rgb)
                    if key in self.config.IMAGE_CROP
                    else rgb
                )
                resized = cv2.resize(
                    cropped_rgb, self.observation_space["images"][key].shape[:2][::-1]
                )
                images[key] = resized[..., ::-1]
                display_images[key] = resized

                should_apply_yolo_aug = False
                aug_seed = None
                if self.USE_YOLO_DATA_AUGMENTATION and key != "side_classifier":
                    self.yolo_aug_rng, aug_key, seed_key = jax.random.split(
                        self.yolo_aug_rng,
                        3,
                    )
                    should_apply_yolo_aug = (
                        float(jax.random.uniform(aug_key))
                        < self.background_randomization_ratio
                    )
                    aug_seed = int(jax.random.randint(seed_key, (), 0, 2**31 - 1))

                if should_apply_yolo_aug:
                    ignore_mask = np.zeros(images[key].shape[:2], dtype=np.uint8)
                    polygon_points = self.yolo_ignore_polygons.get(key)
                    if polygon_points is not None:
                        ignore_mask = make_scaled_polygon_mask(
                            images[key].shape,
                            polygon_points,
                            reference_size=self.yolo_ignore_polygon_reference_size,
                        )
                    images[key] = augment_yoloe_black_chroma_key_texture(
                        images[key],
                        self.yolo_model,
                        self.config.PROMPTS,
                        ignore_mask=ignore_mask,
                        seed=aug_seed,
                    )
                    display_images[key] = images[key][..., ::-1]
                display_images[key + "_full"] = cropped_rgb
                full_res_images[key] = copy.deepcopy(cropped_rgb)

            except queue.Empty:
                input(
                    f"{key} camera frozen. Check connect, then press enter to relaunch..."
                )
                cap.close()
                self.init_cameras(self.config.REALSENSE_CAMERAS)
                return self.get_im()

        # Store full resolution cropped images separately
        if self.save_video:
            self.recording_frames.append(full_res_images)
        if self.display_image:
            self.img_queue.put(display_images)
        return images

    def reset(self, *, options=None, **kwargs):
        self.human_correction = False
        self.human_intervention_steps = 0
        self.last_gripper_act = time.time()
        # requests.post(self.url + "update_param", json=self.config.COMPLIANCE_PARAM)
        if self.save_video:
            self.save_video_recording()

        # self.cycle_count += 1
        # if self.joint_reset_cycle!=0 and self.cycle_count % self.joint_reset_cycle == 0:
        #     self.cycle_count = 0
        #     joint_reset = True

        if (options or {}).get("move_to_reset", True):
            if not self.joint_reset:
                target = copy.deepcopy(self.currpos)
                target[2] = self.config.TARGET_POSE[2] + 0.05
                self.interpolate_move(target, timeout=0.5)
            time.sleep(0.3)
            self.go_to_reset()
        self.curr_path_length = 0

        self._update_currpos()
        obs = self._get_obs()
        self.terminate = False
        return obs, {"succeed": False}

    def interpolate_move(self, goal: np.ndarray, timeout: float):
        """Move the robot to the goal position with linear interpolation."""
        if goal.shape == (6,):
            goal = np.concatenate([goal[:3], euler_2_quat(goal[3:])])
        self._update_currpos()
        self._send_reset_pos_command(goal)
        self._update_currpos()
        time.sleep(timeout)

    def go_to_reset(self):
        """
        The concrete steps to perform reset should be
        implemented each subclass for the specific task.
        Should override this method if custom reset procedure is needed.
        """
        self._update_currpos()
        time.sleep(0.3)

        # Perform joint reset if needed
        if self.joint_reset:
            print("JOINT RESET")
            self.controller.agile.MoveJ(
                self.joint_angle_resetpos.tolist(), self.controller.robot_name
            )
            time.sleep(0.5)

        else:
            self._send_reset_pos_command(self.currpos)

            # Perform Carteasian reset
            if self.randomreset:  # randomize reset position in xy plane
                reset_pose = self.resetpos.copy()
                reset_pose[:2] += np.random.uniform(
                    -self.random_xy_range, self.random_xy_range, (2,)
                )
                euler_random = self._RESET_POSE[3:].copy()
                euler_random[-1] += np.random.uniform(
                    -self.random_rz_range, self.random_rz_range
                )
                reset_pose[3:] = euler_2_quat(euler_random)
                self.interpolate_move(reset_pose, timeout=1)
            else:
                reset_pose = self.resetpos.copy()
                self.interpolate_move(reset_pose, timeout=1)

    def save_video_recording(self):
        try:
            if len(self.recording_frames):
                if not os.path.exists("./videos"):
                    os.makedirs("./videos")

                timestamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")

                for camera_key in self.recording_frames[0].keys():
                    if self.url == "http://127.0.0.1:5000/":
                        video_path = f"./videos/left_{camera_key}_{timestamp}.mp4"
                    else:
                        video_path = f"./videos/right_{camera_key}_{timestamp}.mp4"

                    # Get the shape of the first frame for this camera
                    first_frame = self.recording_frames[0][camera_key]
                    height, width = first_frame.shape[:2]

                    video_writer = cv2.VideoWriter(
                        video_path,
                        cv2.VideoWriter_fourcc(*"mp4v"),
                        10,
                        (width, height),
                    )

                    for frame_dict in self.recording_frames:
                        video_writer.write(frame_dict[camera_key])

                    video_writer.release()
                    print(f"Saved video for camera {camera_key} at {video_path}")

            self.recording_frames.clear()
        except Exception as e:
            print(f"Failed to save video: {e}")

    def close_cameras(self):
        """Close both wrist cameras."""
        try:
            for cap in self.cap.values():
                cap.close()
        except Exception as e:
            print(f"Failed to close cameras: {e}")

    def _recover(self):
        """Internal function to recover the robot from error state."""
        pass

    def _send_reset_pos_command(self, pos: np.ndarray):
        """Internal function to send reset position command to the robot."""
        pos = np.array(pos, dtype=np.float32)
        pos[:3] *= 1000.0
        rotation = Rotation.from_quat(pos[3:])
        euler_angles = rotation.as_euler("xyz", degrees=False)
        euler_angles = np.degrees(euler_angles)
        pos = np.concatenate([pos[:3], euler_angles])
        print("Sending position command to robot: ", pos)
        self.controller.agile.MoveL(pos.tolist(), self.controller.robot_name)

    def _send_pos_command(self, pos: np.ndarray):
        """Internal function to send position command to the robot."""
        # self._recover()
        pos = np.array(pos, dtype=np.float32)
        pos[:3] *= 1000.0
        rotation = Rotation.from_quat(pos[3:])
        euler_angles = rotation.as_euler("xyz", degrees=False)
        euler_angles = np.degrees(euler_angles)
        print("euler_angles: ", euler_angles)
        pos = np.concatenate([pos[:3], euler_angles])
        print("Sending position command to robot: ", pos)
        self.controller.agile.servoL(pos.tolist(), self.controller.robot_name)
        # time.sleep(0.002)
        # self.controller.agile.MoveL(pos.tolist(), self.controller.robot_name)
        # arr = np.array(pos).astype(np.float32)
        # data = {"arr": arr.tolist()}
        # requests.post(self.url + "pose", json=data)

    def _send_gripper_command(self, pos: float, mode="binary"):
        """Internal function to send gripper command to the robot."""

        if mode == "binary":
            if (self.record_gripper_pos == 0.7) and (
                time.time() - self.last_gripper_act > self.gripper_sleep
            ):  # close gripper
                # requests.post(self.url + "close_gripper")
                if pos <= 0.5:
                    # usb_gripper_control(0)
                    self.last_gripper_act = time.time()
                    time.sleep(self.gripper_sleep)
                    self.record_gripper_pos = 0.2
            elif (self.record_gripper_pos == 0.2) and (
                time.time() - self.last_gripper_act > self.gripper_sleep
            ):  # open gripper
                # requests.post(self.url + "open_gripper")
                if pos > 0.5:
                    # usb_gripper_control(1)
                    self.last_gripper_act = time.time()
                    time.sleep(self.gripper_sleep)
                    self.record_gripper_pos = 0.7
            else:
                return

        elif mode == "continuous":
            raise NotImplementedError("Continuous gripper control is optional")

    def _get_tcp_force(self) -> np.ndarray:
        """Internal function to get the current TCP force."""
        tcp_force = self.controller.get_tcp_force()
        tcp_force = np.array(tcp_force, dtype=np.float32)
        return tcp_force

    def _update_currpos(self):
        """
        Internal function to get the latest state of the robot and its gripper.
        """
        # ps = requests.post(self.url + "getstate").json()
        if self.controller:
            tcp_pos = self.controller.get_current_cartesian_pose()
            now = time.monotonic()
            print("Current TCP position:", tcp_pos)
            joint_pos = self.controller.get_current_joint_angles()
            tcp_force = self.controller.get_tcp_force()
            tcp_pos = np.array(tcp_pos, dtype=np.float32)
            tcp_pos[:3] = tcp_pos[:3] / 1000
            rad_list = [rad * (math.pi / 180) for rad in tcp_pos[3:]]
            tcp_pos[3:] = np.array(rad_list)

            rotations = Rotation.from_euler("xyz", tcp_pos[3:])
            quaternions = rotations.as_quat()

            tcp_pose = np.concatenate([tcp_pos[:3], quaternions])

            self.currpos = tcp_pose
            # self.currpos = self.nextpos
            last_tcp_time = getattr(self, "last_tcp_time", None)
            if last_tcp_time is None:
                self.currvel = np.zeros(6)
            else:
                dt = max(now - last_tcp_time, 1e-6)
                linear_velocity = (tcp_pos[:3] - self.last_tcp_pos[:3]) / dt
                current_rotation = Rotation.from_euler("xyz", tcp_pos[3:])
                prev_rotation = Rotation.from_euler("xyz", self.last_tcp_pos[3:])
                angular_velocity = self.calculate_angular_velocity(
                    current_rotation, prev_rotation, dt
                )
                self.currvel = np.concatenate([linear_velocity, angular_velocity])
            self.last_tcp_pos = tcp_pos.copy()
            self.last_tcp_time = now
            self.currforce = np.array(tcp_force[:3])
            self.currtorque = np.array(tcp_force[3:])
            # self.currjacobian = np.reshape(np.array(ps["jacobian"]), (6, 7))

            self.qpos = np.array(joint_pos)

            # self.dq = (self.q - self.last_dof_pos) / (1 / self.hz)
            # self.last_dof_pos = self.q

    def update_currpos(self):
        """
        Internal function to get the latest state of the robot and its gripper.
        """
        # ps = requests.post(self.url + "getstate").json()
        if self.controller:
            tcp_pos = self.controller.get_current_cartesian_pose()
            now = time.monotonic()
            print("Current TCP position:", tcp_pos)
            joint_pos = self.controller.get_current_joint_angles()
            tcp_force = self.controller.get_tcp_force()
            tcp_pos = np.array(tcp_pos, dtype=np.float32)
            tcp_pos[:3] = tcp_pos[:3] / 1000
            rad_list = [rad * (math.pi / 180) for rad in tcp_pos[3:]]
            tcp_pos[3:] = np.array(rad_list)

            rotations = Rotation.from_euler("xyz", tcp_pos[3:])
            quaternions = rotations.as_quat()

            tcp_pose = np.concatenate([tcp_pos[:3], quaternions])

            self.currpos = tcp_pose
            # self.currpos = self.nextpos
            last_tcp_time = getattr(self, "last_tcp_time", None)
            if last_tcp_time is None:
                self.currvel = np.zeros(6)
            else:
                dt = max(now - last_tcp_time, 1e-6)
                linear_velocity = (tcp_pos[:3] - self.last_tcp_pos[:3]) / dt
                current_rotation = Rotation.from_euler("xyz", tcp_pos[3:])
                prev_rotation = Rotation.from_euler("xyz", self.last_tcp_pos[3:])
                angular_velocity = self.calculate_angular_velocity(
                    current_rotation, prev_rotation, dt
                )
                self.currvel = np.concatenate([linear_velocity, angular_velocity])
            self.last_tcp_pos = tcp_pos.copy()
            self.last_tcp_time = now
            self.currforce = np.array(tcp_force[:3])
            self.currtorque = np.array(tcp_force[3:])
            # self.currjacobian = np.reshape(np.array(ps["jacobian"]), (6, 7))

            self.qpos = np.array(joint_pos)

            # self.dq = (self.q - self.last_dof_pos) / (1 / self.hz)
            # self.last_dof_pos = self.q

    def _get_tcp_pos(self) -> np.ndarray:
        """
        Get the current TCP position of the robot in the format of [x, y, z, rx, ry, rz]
        """
        tcp_pos = self.controller.get_current_cartesian_pose(self.controller.robot_name)
        tcp_pos = np.array(tcp_pos, dtype=np.float32)
        tcp_pos[:3] = tcp_pos[:3] / 1000
        rad_list = [rad * (math.pi / 180) for rad in tcp_pos[3:]]
        tcp_pos[3:] = rad_list
        return tcp_pos

    def _get_dof_pos(self) -> list:
        """
        Get the current joint position of the robot in the format of [joint1, joint2, ..., joint7]
        """
        joint_pos = self.controller.get_current_joint_angles()
        return joint_pos

    def _get_obs(self) -> dict:
        images = self.get_im()
        if gripper_controller.is_connected:
            self.curr_gripper_pos = gripper_controller.get_opening()
        state_observation = {
            "tcp_pose": self.currpos,
            "tcp_vel": self.currvel,
            "tcp_force": self.currforce,
            "tcp_torque": self.currtorque,
            "dof_pos": self.qpos,
            # "dof_vel": self.dq,
            "gripper_pose": np.array([self.curr_gripper_pos], dtype=np.float32),
        }
        return copy.deepcopy(dict(images=images, state=state_observation))

    def close(self):
        self._stop_feedforward_speed_worker()
        if hasattr(self, "listener"):
            self.listener.stop()
        self.close_cameras()
        if self.display_image:
            self.img_queue.put(None)
            cv2.destroyAllWindows()
            self.displayer.join()
