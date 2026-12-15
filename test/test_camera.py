import pyrealsense2 as rs
import numpy as np
import cv2


class RealSenseCameraD405:
    def __init__(
        self,
        serial_number,
        resolution=(640, 480),
        enable_depth=False,
        fps=30,
        exposure_us=40000,
    ):
        self.enable_depth = enable_depth
        self.resolution = resolution
        self.fps = fps
        self.pipeline = rs.pipeline()
        self.config = rs.config()
        self.config.enable_device(serial_number)
        self.config.enable_stream(
            rs.stream.color,
            self.resolution[0],
            self.resolution[1],
            rs.format.bgr8,
            self.fps,
        )
        if self.enable_depth:
            self.config.enable_stream(
                rs.stream.depth,
                self.resolution[0],
                self.resolution[1],
                rs.format.z16,
                self.fps,
            )
            self.align = rs.align(rs.stream.color)
        self.cfg = self.pipeline.start(self.config)

        self.profile = self.cfg.get_stream(rs.stream.color)
        self.intr = self.profile.as_video_stream_profile().get_intrinsics()

        self.sensor = self.cfg.get_device().query_sensors()[0]
        if exposure_us is not None:
            self.sensor.set_option(rs.option.enable_auto_exposure, 0)
            self.sensor.set_option(rs.option.exposure, exposure_us)
        else:
            self.sensor.set_option(rs.option.enable_auto_exposure, 1)

        if enable_depth:
            self.depth_profile = self.cfg.get_stream(rs.stream.depth)
            self.depth_intrinsics = (
                self.depth_profile.as_video_stream_profile().get_intrinsics()
            )

        self.camera_matrix = np.array(
            [
                [self.intr.fx, 0, self.intr.ppx],
                [0, self.intr.fy, self.intr.ppy],
                [0, 0, 1],
            ]
        )
        self.dist_coeffs = np.array(self.intr.coeffs)
        # self.point_3d_1 = rs.rs2_deproject_pixel_to_point(self.depth_intrinsics, [u, v], depth_value)

    def get_frames(self):
        frames = self.pipeline.wait_for_frames()
        if self.enable_depth:
            aligned_frames = self.align.process(frames)
            depth_frame = aligned_frames.get_depth_frame()
            color_frame = aligned_frames.get_color_frame()
            if color_frame and depth_frame:
                color_image = np.asanyarray(color_frame.get_data())
                depth_image = np.asanyarray(depth_frame.get_data())
                return color_image, depth_image
            else:
                return None, None
        else:
            color_frame = frames.get_color_frame()
            if color_frame:
                color_image = np.asanyarray(color_frame.get_data())
                return color_image
            else:
                return None

    def stop(self):
        self.pipeline.stop()


def main():
    context = rs.context()
    devices = context.query_devices()

    serial_numbers = []
    for device in devices:
        serial = device.get_info(rs.camera_info.serial_number)
        serial_numbers.append(serial)
        print(f"找到设备: {serial}")

    # if len(devices) < 2:
    #     print("需要至少2个RealSense设备")
    #     return

    camera1 = RealSenseCameraD405(serial_numbers[0], enable_depth=False)
    camera2 = RealSenseCameraD405(serial_numbers[1], enable_depth=False)
    # camera3 = RealSenseCameraD405(serial_numbers[2])
    print(camera1.camera_matrix)
    try:
        while True:
            if camera1.enable_depth == False:
                color1 = camera1.get_frames()
                color2 = camera2.get_frames()
                # color3 = camera3.get_frames()

                cv2.imshow("Camera 1 - Color", color1)
                cv2.imshow("Camera 2 - Color", color2)
                # cv2.imshow("Camera 3 - Color", color3[170:298,310:438,:])
                # cv2.imshow("Camera 3 - Color", color3)

            if cv2.waitKey(1) & 0xFF == ord("q"):
                break

    finally:
        camera1.stop()
        camera2.stop()
        # camera3.stop()
        cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
