import base64
import json
import pickle
import socket
import struct

import cv2
import numpy as np
import pyrealsense2 as rs
from franka_env.camera.rs_capture import RSCapture


class BrainClient:
    def __init__(self, calibration_path, server_host="localhost", server_port=1111):
        with open(calibration_path) as stream:
            calibration = json.load(stream)
        if (
            calibration.get("quality_status") == "NOT_PASSED"
            or calibration.get("safe_for_robot_control") is False
        ):
            raise ValueError("D435 hand-eye calibration is not valid for robot control")
        self.cam_to_base = np.asarray(calibration["T_cam2base"], dtype=float)
        if self.cam_to_base.shape != (4, 4) or not np.isfinite(self.cam_to_base).all():
            raise ValueError("Expected a finite 4x4 T_cam2base matrix")
        camera = calibration["session"]["camera"]
        self.server_address = (server_host, server_port)
        self.camera = RSCapture.d435(camera["serial_number"], camera["image_size_wh"])

    def detect_point(self, image, text_prompt):
        _, encoded = cv2.imencode(".png", image)
        request = pickle.dumps({
            "type": "point",
            "mask_image": base64.b64encode(encoded),
            "text_prompt": text_prompt,
        })
        with socket.create_connection(self.server_address, timeout=30) as connection:
            connection.sendall(struct.pack(">I", len(request)) + request)
            with connection.makefile("rb") as stream:
                (size,) = struct.unpack(">I", stream.read(4))
                response = pickle.loads(stream.read(size))
        if response["status"] != "success":
            raise RuntimeError(response["message"])
        return response["detected_point"]

    def locate(self, text_prompt):
        frames = self.camera.read_frames()
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        if not color or not depth:
            raise RuntimeError("Missing D435 color or aligned depth frame")
        image = np.asanyarray(color.get_data())
        point = self.detect_point(image, text_prompt)
        column, row = point["x"], point["y"]
        if not (0 <= column < image.shape[1] and 0 <= row < image.shape[0]):
            raise ValueError(f"Point outside D435 image: {point}")
        distance = depth.get_distance(column, row)
        if not np.isfinite(distance) or distance <= 0:
            raise ValueError(f"Invalid D435 depth at ({column}, {row}): {distance}")
        intrinsics = color.profile.as_video_stream_profile().get_intrinsics()
        position = rs.rs2_deproject_pixel_to_point(intrinsics, [column, row], distance)
        base_position = self.cam_to_base @ [*position, 1.0]
        if not np.isfinite(base_position).all():
            raise ValueError("Invalid D435 position in robot base frame")
        return base_position[:3]

    def close(self):
        self.camera.close()
