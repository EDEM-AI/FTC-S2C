import argparse
import time
from contextlib import closing

from serl_launcher.utils.motion_planning_client import BrainClient


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Locate a point with the D435 without moving the robot.")
    parser.add_argument("--d435_calibration", required=True)
    parser.add_argument("--vlm_host", default="192.168.3.77")
    parser.add_argument("--prompt", required=True)
    args = parser.parse_args()
    with closing(BrainClient(args.d435_calibration, args.vlm_host)) as brain:
        time.sleep(3)
        print("Position in robot base frame (m):", brain.locate(args.prompt))
