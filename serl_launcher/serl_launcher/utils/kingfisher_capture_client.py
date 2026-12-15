import socket
from pathlib import Path


KINGFISHER_DIR = Path(__file__).resolve().parents[3] / "kingfisher_data"
RGB_DIR = KINGFISHER_DIR / "foundation_pose_test_images/rgb"


class SimpleCaptureClient:
    def __init__(self, server_host="192.168.11.39", server_port=5000):
        self.server_host = server_host
        self.server_port = server_port
        self.socket = None

    def connect(self):
        self.socket = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self.socket.connect((self.server_host, self.server_port))
        print(f"Connected to {self.server_host}:{self.server_port}")

    def disconnect(self):
        if self.socket:
            try:
                self.socket.sendall(b"QUIT")
            except:
                pass
            self.socket.close()
            self.socket = None

    def capture(self) -> str:
        """发送捕获信号，返回服务器状态"""
        if not self.socket:
            raise ConnectionError("Not connected")

        self.socket.sendall(b"CAPTURE")
        response = self.socket.recv(1024).decode()
        return response
