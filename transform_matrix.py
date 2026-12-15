import numpy as np
from scipy.spatial.transform import Rotation as R
import open3d as o3d
from serl_launcher.utils.kingfisher_capture_client import KINGFISHER_DIR


def xyz_rpy_to_matrix(xyz, rpy, degrees=False):
    """
    Convert XYZ position and RPY Euler angles to 4x4 transformation matrix

    Args:
    - xyz: [x, y, z] position coordinates
    - rpy: [roll, pitch, yaw] Euler angles
    - degrees: If True, rpy is in degrees; if False, rpy is in radians

    Returns:
    - matrix: 4x4 homogeneous transformation matrix
    """
    matrix = np.eye(4)
    matrix[:3, 3] = xyz
    r = R.from_euler("xyz", rpy, degrees=degrees)
    matrix[:3, :3] = r.as_matrix()
    return matrix


def matrix_to_xyz_rpy(matrix, degrees=False):
    """
    Convert 4x4 transformation matrix to XYZ position and RPY Euler angles

    Args:
    - matrix: 4x4 homogeneous transformation matrix
    - degrees: If True, returned rpy is in degrees; if False, rpy is in radians

    Returns:
    - xyz: [x, y, z] position coordinates
    - rpy: [roll, pitch, yaw] Euler angles
    """
    xyz = matrix[:3, 3]
    r = R.from_matrix(matrix[:3, :3])
    rpy = r.as_euler("xyz", degrees=degrees)
    return xyz, rpy


def radians_to_degrees(radians):
    """Convert angles from radians to degrees"""
    return np.degrees(radians)


def degrees_to_radians(degrees):
    """Convert angles from degrees to radians"""
    return np.radians(degrees)


def print_matrix_info(name, matrix):
    """Print matrix information"""
    print(f"\n{name}:")
    print(matrix)
    xyz, rpy = matrix_to_xyz_rpy(matrix, degrees=True)
    print(f"Position: [{xyz[0]:.4f}, {xyz[1]:.4f}, {xyz[2]:.4f}]")
    print(f"RPY (degrees): [{rpy[0]:.2f}, {rpy[1]:.2f}, {rpy[2]:.2f}]")


def main():
    print("=" * 70)
    print("XYZ-RPY and Hand-Eye Calibration Matrix Verification")
    print("=" * 70)

    # 1. Define hand-eye calibration matrix (camera to robot base)
    hand_eye_matrix = np.array(
        [
            [
                0.4567565184927355,
                -0.6864743376597152,
                0.5657971956001996,
                -0.36790492884170783,
            ],
            [
                -0.8879911804208467,
                -0.3136970254520149,
                0.33625264269199323,
                0.19037810378566294,
            ],
            [
                -0.053339912909440526,
                -0.6560085060098025,
                -0.7528663186340591,
                0.5866930131104046,
            ],
            [0.0, 0.0, -0.0, 1.0],
        ]
    )

    # 2. Define Foundation Pose output (object pose in camera coordinate system)
    foundation_pose_output = np.load(
        f"{KINGFISHER_DIR}/foundation_pose_test_images/foundation_pose/object_init_pose_0.npy"
    )

    # 3. Calculate robot current pose matrix (from given XYZ+RPY)
    # Robot current pose: x=651.29mm, y=371.41mm, z=161.33mm, roll=-2.58°, pitch=0.79°, yaw=116.39°
    # Note: Need to convert mm to m
    robot_current_xyz = [
        651.29 / 1000,
        371.41 / 1000,
        161.33 / 1000,
    ]  # Convert to meters
    # robot_current_rpy = [-2.58, 0.79, 116.39]  # degrees

    robot_current_rpy = [0, 0, 2]
    reconstructed_obj_matrix = xyz_rpy_to_matrix(
        robot_current_xyz, robot_current_rpy, degrees=False
    )
    print_matrix_info(
        "Reconstructed object transformation matrix", reconstructed_obj_matrix
    )

    result2 = hand_eye_matrix @ foundation_pose_output
    print("\nResult matrix:")
    print(result2)

    # Uncomment to save coordinate frame
    # mesh_frame = o3d.geometry.TriangleMesh.create_coordinate_frame(size=0.05)
    # mesh_frame.transform(result2)
    # o3d.io.write_triangle_mesh("object_frame.ply", mesh_frame)
    # print("Saved robot coordinate frame: robot_frame.ply")


if __name__ == "__main__":
    main()
