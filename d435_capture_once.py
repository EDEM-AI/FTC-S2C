import argparse
import time
from contextlib import closing
from pathlib import Path

import cv2
import numpy as np
from franka_env.camera.rs_capture import RSCapture


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Save a D435 color frame and aligned depth.")
    parser.add_argument("--serial", required=True)
    parser.add_argument("--save-dir", type=Path, default=Path("d435_data"))
    parser.add_argument("--index", type=int)
    args = parser.parse_args()
    args.save_dir.mkdir(parents=True, exist_ok=True)
    index = args.index
    if index is None:
        index = max((int(path.stem[6:]) for path in args.save_dir.glob("color_*.png")), default=-1) + 1

    with closing(RSCapture.d435(args.serial)) as camera:
        time.sleep(3)
        frames = camera.read_frames()
        depth = frames.get_depth_frame()
        for name, frame in (("color", frames.get_color_frame()), ("depth", depth)):
            path = args.save_dir / f"{name}_{index}.png"
            if not cv2.imwrite(str(path), np.asanyarray(frame.get_data())):
                raise RuntimeError(f"Failed to save {path}")
            print(path)
        print(f"Depth unit: {depth.get_units()} m")
