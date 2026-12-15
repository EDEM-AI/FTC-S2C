import os
import torch
import argparse
import time
import cv2
import json
import numpy as np
import socket
import struct
import pickle
import io
import base64
from PIL import Image
import threading
import sys
import traceback
from pathlib import Path
from io import BytesIO

# Import MolmoPoint
from transformers import AutoProcessor, AutoModelForImageTextToText


class MolmoPointDetector:
    """
    MolmoPoint VLM-based point detection for object localization
    """

    def __init__(
        self,
        checkpoint_dir="/NAS-NFS/qiaoguanren/MolmoPoint-8B/snapshots/188130f961c8e0888a34e11121a1423c461a01ba",
    ):
        self.model = None
        self.processor = None
        self.checkpoint_dir = checkpoint_dir
        self.setup_model()

    def setup_model(self):
        """Initialize MolmoPoint model"""
        print("[MolmoPointDetector] Loading model...")

        # Load model
        self.model = AutoModelForImageTextToText.from_pretrained(
            self.checkpoint_dir,
            trust_remote_code=True,
            dtype=torch.bfloat16,
            device_map={"": 0},
        )

        # Load processor
        self.processor = AutoProcessor.from_pretrained(
            self.checkpoint_dir,
            trust_remote_code=True,
            padding_side="left",
        )

        print("[MolmoPointDetector] Model initialized successfully")

    def encode_image_to_base64(self, image):
        """
        Encode image to base64 string

        Args:
            image: Input image (BGR format from OpenCV)

        Returns:
            base64 encoded string
        """
        # Convert BGR to RGB
        if len(image.shape) == 3 and image.shape[2] == 3:
            image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        else:
            image_rgb = image

        # Convert to PIL Image
        pil_image = Image.fromarray(image_rgb)

        # Encode to base64
        buffer = BytesIO()
        pil_image.save(buffer, format="JPEG", quality=95)
        img_str = base64.b64encode(buffer.getvalue()).decode("utf-8")

        return img_str

    def detect_point(self, image, text_prompt="Point to the white charger"):
        """
        Detect point location using MolmoPoint VLM

        Args:
            image: Input image (BGR format from OpenCV)
            text_prompt: Text prompt for point detection

        Returns:
            point: Dictionary containing x, y coordinates and confidence
            mask: None (MolmoPoint doesn't output masks, just points)
        """
        try:
            img_b64 = image

            # Prepare observation
            obs = {"img_b64": img_b64, "prompt": text_prompt}

            # Call model to get point
            points = self.point_location(obs)

            if points is None or len(points) == 0:
                print("[MolmoPointDetector] No points detected")
                return None, None

            # Process first point
            point = points[0] if len(points.shape) == 1 else points[0]

            # Extract coordinates (convert to integers)
            if len(point) >= 2:
                x, y = int(point[2]), int(point[3])

                object_point = {
                    "x": x,
                    "y": y,
                    "confidence": 1.0,  # MolmoPoint doesn't provide confidence
                }

                print(f"[MolmoPointDetector] Detected point at ({x}, {y})")
                return None, object_point  # No mask, just point

            return None, None

        except Exception as e:
            print(f"[MolmoPointDetector] Error: {e}")
            traceback.print_exc()
            return None, None

    def point_location(self, obs):
        """
        Call MolmoPoint model to get point coordinates

        Args:
            obs: Dictionary containing img_b64 and prompt

        Returns:
            numpy array of point coordinates
        """
        try:
            # Decode image from base64
            jpg_b64 = obs["img_b64"]
            image_bytes = base64.b64decode(jpg_b64)
            image = Image.open(BytesIO(image_bytes)).convert("RGB")

            prompt = obs["prompt"]

            # Prepare messages
            image_messages = [
                {
                    "role": "user",
                    "content": [
                        {"type": "text", "text": prompt},
                        {"type": "image", "image": image},
                    ],
                }
            ]

            # Process inputs
            inputs = self.processor.apply_chat_template(
                image_messages,
                tokenize=True,
                add_generation_prompt=True,
                return_tensors="pt",
                return_dict=True,
                padding=True,
                return_pointing_metadata=True,
            )

            metadata = inputs.pop("metadata")
            inputs = {k: v.to("cuda") for k, v in inputs.items()}

            # Model inference
            torch.cuda.synchronize()
            start_time = time.perf_counter()

            with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
                output = self.model.generate(
                    **inputs,
                    logits_processor=self.model.build_logit_processor_from_inputs(
                        inputs
                    ),
                    max_new_tokens=200,
                )

            torch.cuda.synchronize()
            end_time = time.perf_counter()
            print(
                f"[MolmoPointDetector] Inference time: {end_time - start_time:.2f} seconds"
            )

            # Extract points
            generated_tokens = output[:, inputs["input_ids"].size(1) :]
            generated_text = self.processor.post_process_image_text_to_text(
                generated_tokens,
                skip_special_tokens=False,
                clean_up_tokenization_spaces=False,
            )[0]

            points = self.model.extract_image_points(
                generated_text,
                metadata["token_pooling"],
                metadata["subpatch_mapping"],
                metadata["image_sizes"],
            )

            return np.array(points)

        except Exception as e:
            print(f"[MolmoPointDetector] Error in point_location: {e}")
            traceback.print_exc()
            return None

    def visualize_point_on_image(self, image, point, save_path, text_prompt):
        """
        Visualize the detected point on the image

        Args:
            image: Original image (BGR format)
            point: Dictionary with x, y coordinates
            save_path: Path to save the visualization
            text_prompt: Text prompt used for detection
        """
        # Create a copy of the image for visualization
        vis_image = image.copy()

        # Draw the detected point
        if point:
            x, y = point["x"], point["y"]
            # Draw a circle at the point
            cv2.circle(vis_image, (x, y), 8, (0, 255, 0), -1)  # Green filled circle
            cv2.circle(vis_image, (x, y), 10, (255, 255, 255), 2)  # White outline

            # Draw crosshair
            cv2.line(vis_image, (x - 15, y), (x + 15, y), (0, 255, 0), 2)
            cv2.line(vis_image, (x, y - 15), (x, y + 15), (0, 255, 0), 2)

            # Add text prompt
            cv2.putText(
                vis_image,
                text_prompt,
                (x + 15, y - 10),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2,
            )

        cv2.imwrite(save_path, vis_image)
        print(f"[MolmoPointDetector] Saved visualization to {save_path}")

        return vis_image


class StereoDepthEstimator:
    """
    Stereo depth estimation using IGEV-Stereo model
    """

    def __init__(self, args):
        self.args = args
        self.model = None
        self.padder = None
        self.dtype = torch.float16
        self.setup_model()

    def setup_model(self):
        """Initialize stereo vision model"""
        from core.igev_stereo import IGEVStereo
        from core.utils.utils import setup_seed, StereoPadder
        from core.utils.shell_utils import download, urljoin

        setup_seed(1234)

        # Download model file if not exists
        if not os.path.exists(self.args.restore_ckpt):
            base_url = "http://192.168.3.120/MixedAI/dlia/igev/release/v0.3"
            url = urljoin(base_url, self.args.restore_ckpt)
            download(url, save_dir="./")

        # Initialize model
        self.model = IGEVStereo(self.args).to(self.dtype)
        self.model.load_state_dict(torch.load(self.args.restore_ckpt))
        self.model.cuda()
        self.model.eval()

        self.padder = StereoPadder(divisor=32)

        # Warmup model
        with torch.no_grad():
            self.model(
                torch.rand(1, 3, 32, 32).to(self.dtype).cuda(),
                torch.rand(1, 3, 32, 32).to(self.dtype).cuda(),
            )
        print("[StereoDepthEstimator] Model initialized successfully")

    def compute_depth(self, left_image, right_image, cam_param):
        """
        Compute depth map from stereo images

        Args:
            left_image: Left camera image (BGR format)
            right_image: Right camera image (BGR format)
            cam_param: Camera parameters dictionary

        Returns:
            depth_normalized: Depth map in uint16 format (mm)
            inference_time: Time taken for inference
        """
        # Preprocess images
        left_ori_img = left_image.copy()

        # Convert to tensor
        left_tensor = (
            torch.from_numpy(left_image).permute(2, 0, 1).to(self.dtype).cuda()
        )
        right_tensor = (
            torch.from_numpy(right_image).permute(2, 0, 1).to(self.dtype).cuda()
        )
        left_tensor = self.padder.pad(left_tensor)[None]
        right_tensor = self.padder.pad(right_tensor)[None]

        # Extract camera parameters
        rect_cam_k = cam_param["rect_cam_k"]
        baseline = cam_param["baseline"]
        fx = rect_cam_k[0][0] * 2
        fy = rect_cam_k[1][1] * 2
        cx = rect_cam_k[0][2] * 2
        cy = rect_cam_k[1][2] * 2

        # Inference
        start_time = time.time()
        with torch.no_grad():
            output = self.model(left_tensor, right_tensor)
        inference_time = time.time() - start_time

        # Post-processing
        disp = self.padder.unpad(output.squeeze())
        disp = disp.detach().cpu().numpy()

        # Post-process 1: Set invalid disparities (right view out-of-bounds) to inf
        yy, xx = np.meshgrid(
            np.arange(disp.shape[0]), np.arange(disp.shape[1]), indexing="ij"
        )
        us_right = xx - disp
        invalid = us_right < 0
        disp[invalid] = np.inf

        # Post-process 2: Set disparities > max_disp to inf
        disp[disp > self.args.max_disp] = np.inf

        # Post-process 3: Set black pixels to inf
        rectify_invalid_mask = left_ori_img.sum(2) == 0
        disp[rectify_invalid_mask] = np.inf

        # Convert disparity to depth
        depth_img = (fx * baseline) / disp
        depth_img = np.nan_to_num(depth_img, nan=0.0, posinf=0.0, neginf=0.0)

        # Convert to 16-bit depth map (mm)
        depth_normalized = (depth_img * 1000).astype(np.uint16)

        return depth_normalized, inference_time


class BrainServer:
    """
    TCP server for depth estimation and point detection using MolmoPoint VLM
    """

    def __init__(self, host="0.0.0.0", port=8888):
        self.host = host
        self.port = port
        self.server_socket = None
        self.stereo_estimator = None
        self.point_detector = None
        self.running = True

    def init_services(self):
        self.point_detector = MolmoPointDetector()

    def init_stereo(self):
        parser = argparse.ArgumentParser()
        parser.add_argument("--restore_ckpt", default="igev_base_243w_bs384.pth")
        parser.add_argument("--corr_levels", type=int, default=2)
        parser.add_argument("--corr_radius", type=int, default=4)
        parser.add_argument("--n_downsample", type=int, default=2)
        parser.add_argument("--n_gru_layers", type=int, default=3)
        parser.add_argument("--hidden_dims", nargs="+", type=int, default=[128] * 3)
        parser.add_argument("--max_disp", type=int, default=256)
        parser.add_argument("--iters", type=int, default=16)
        args = parser.parse_args([])

        self.stereo_estimator = StereoDepthEstimator(args)

    def start(self):
        """Start the server"""
        self.init_services()

        self.server_socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.server_socket.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self.server_socket.bind((self.host, self.port))
        self.server_socket.listen(5)

        print(f"[BrainServer] Server listening on {self.host}:{self.port}")

        try:
            while self.running:
                # Set timeout to allow checking running flag
                self.server_socket.settimeout(1.0)
                try:
                    client_socket, client_address = self.server_socket.accept()
                    print(f"[BrainServer] Connection from {client_address}")

                    # Handle client in separate thread
                    client_thread = threading.Thread(
                        target=self.handle_client, args=(client_socket, client_address)
                    )
                    client_thread.daemon = True
                    client_thread.start()

                except socket.timeout:
                    continue

        except KeyboardInterrupt:
            print("\n[BrainServer] Shutting down server...")
        finally:
            if self.server_socket:
                self.server_socket.close()

    def recv_all(self, sock, n):
        """Receive exactly n bytes of data"""
        data = b""
        while len(data) < n:
            packet = sock.recv(n - len(data))
            if not packet:
                return None
            data += packet
        return data

    def send_data(self, sock, data):
        """Send data with length prefix"""
        try:
            data_bytes = pickle.dumps(data)
            sock.sendall(struct.pack(">I", len(data_bytes)))
            sock.sendall(data_bytes)
        except Exception as e:
            print(f"[BrainServer] Error sending data: {e}")
            raise

    def recv_data(self, sock):
        """Receive data with length prefix"""
        try:
            # Receive data length
            len_data = self.recv_all(sock, 4)
            if not len_data:
                return None
            data_len = struct.unpack(">I", len_data)[0]

            # Check for unreasonable data length
            if data_len > 100 * 1024 * 1024:  # 100MB limit
                print(f"[BrainServer] Data too large: {data_len} bytes")
                return None

            # Receive data
            data_bytes = self.recv_all(sock, data_len)
            if not data_bytes:
                return None

            return pickle.loads(data_bytes)

        except Exception as e:
            print(f"[BrainServer] Error receiving data: {e}")
            return None

    def handle_client(self, client_socket, client_address):
        """Handle client requests"""
        try:
            # Set socket timeout
            client_socket.settimeout(30.0)  # 30 second timeout

            while True:
                # Receive request
                request = self.recv_data(client_socket)
                if request is None:
                    break

                request_type = request.get("type", "process")
                print(
                    f"[BrainServer] Received {request_type} request from {client_address}"
                )

                if request_type in ("point", "process"):
                    result = self.process_request(request)
                    self.send_data(client_socket, result)
                elif request_type == "health":
                    self.send_data(client_socket, {"status": "healthy"})
                else:
                    self.send_data(
                        client_socket,
                        {"status": "error", "message": "Unknown request type"},
                    )

        except socket.timeout:
            print(f"[BrainServer] Timeout from {client_address}")
        except Exception as e:
            print(f"[BrainServer] Error handling client {client_address}: {e}")
            traceback.print_exc()
        finally:
            client_socket.close()
            print(f"[BrainServer] Connection closed from {client_address}")

    def process_request(self, request):
        """Process the actual request"""
        try:
            detection_image = request["mask_image"]
            text_prompt = request["text_prompt"]
            _, detected_point = self.point_detector.detect_point(detection_image, text_prompt)
            if detected_point is None:
                return {"status": "error", "message": "No point detected in the image"}

            # Decode images
            def decode_image(image_data):
                nparr = np.frombuffer(image_data, np.uint8)
                img = cv2.imdecode(nparr, cv2.IMREAD_COLOR)
                if img is None:
                    raise ValueError("Failed to decode image")
                return img

            point_only = request.get("type") == "point"
            left_image = decode_image(base64.b64decode(detection_image) if point_only else request["left_image"])
            self.point_detector.visualize_point_on_image(
                left_image, detected_point, "visualization.png", text_prompt
            )
            if point_only:
                return {"status": "success", "detected_point": detected_point}

            # 2. Compute depth map
            print(f"[BrainServer] Computing depth map...")
            if self.stereo_estimator is None:
                self.init_stereo()
            depth_normalized, inference_time = self.stereo_estimator.compute_depth(
                left_image, decode_image(request["right_image"]), request["cam_param"]
            )

            # 3. Get depth value at detected point
            x, y = detected_point["x"], detected_point["y"]
            depth_value = None
            if (
                0 <= y < depth_normalized.shape[0]
                and 0 <= x < depth_normalized.shape[1]
            ):
                depth_value = float(depth_normalized[y, x]) / 1000.0
                print(f"[BrainServer] Depth at ({x}, {y}): {depth_value:.3f}m")
            else:
                print(
                    f"[BrainServer] Point ({x}, {y}) is out of depth map bounds {depth_normalized.shape}"
                )

            # 4. Encode depth map
            depth_buffer = io.BytesIO()
            depth_img = Image.fromarray(depth_normalized)
            depth_img.save(depth_buffer, format="PNG")
            depth_encoded = depth_buffer.getvalue()

            # 5. Return result
            return {
                "status": "success",
                "detected_point": {
                    "x": detected_point["x"],
                    "y": detected_point["y"],
                    "depth": depth_value,
                    "confidence": detected_point.get("confidence", 1.0),
                },
                "depth_normalized": depth_encoded,
                "inference_time": inference_time,
                "depth_shape": depth_normalized.shape,
                "text_prompt": text_prompt,
            }

        except Exception as e:
            print(f"[BrainServer] Error processing request: {e}")
            traceback.print_exc()
            return {"status": "error", "message": str(e)}


if __name__ == "__main__":
    server = BrainServer(host="0.0.0.0", port=1111)
    server.start()
