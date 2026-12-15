"""
机械臂位置查询测试和根据末端执行器位姿走点
"""

import json
import logging
import os

from Function0603 import Initialize
from Function0603 import AGILE_Instruction

# 配置日志
logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


class SimpleRobotController:
    """简化的机械臂控制器"""

    def __init__(self, robot_name="ROBOT1"):
        # 加载配置文件
        self.init, self.log_msg = Initialize.load_config("agile_config.json")

        # 初始化AGILE机械臂控制接口
        self.agile = AGILE_Instruction(self.init, self.log_msg)
        self.robot_name = robot_name

    def initialize_robot(self):
        """初始化机械臂"""
        print("正在初始化机械臂...")
        self.agile.initialize()
        # self.agile.sync_GoHome(self.robot_name)
        if self.robot_name == "ROBOT1":
            print(
                self.agile.DianaApi1.changeControlMode(
                    self.agile.DianaApi1.mode_e.T_MODE_CART_IMPEDANCE,
                    self.agile.init[self.robot_name]["IP"],
                )
            )
        else:
            print(
                self.agile.DianaApi.changeControlMode(
                    self.agile.DianaApi.mode_e.T_MODE_JOINT_IMPEDANCE,
                    self.agile.init[self.robot_name]["IP"],
                )
            )
        print("机械臂初始化完成！")

    def get_tcp_impeda(self, robot_name):
        """获取机械臂当前TCP阻抗参数"""
        print(f"\n=== 获取{robot_name}当前TCP阻抗参数 ===")

        try:
            # 选择对应的API和IP地址
            api = (
                self.agile.DianaApi1 if robot_name == "ROBOT1" else self.agile.DianaApi
            )
            ipAddress = self.agile.init[robot_name]["IP"]
            arrStiff = [0] * 6
            dblDamp = [0] * 6
            api.getCartImpeda(arrStiff, dblDamp, ipAddress)

            print(f"=== {robot_name}当前TCP阻抗参数 ===")

            return arrStiff, dblDamp
        except Exception as e:
            print(f"获取TCP阻抗参数失败: {str(e)}")

    def set_tcp_impeda(self, robot_name, arrStiff, dblDamp):
        """设置机械臂当前TCP阻抗参数"""
        print(f"\n=== 设置{robot_name}当前TCP阻抗参数 ===")

        try:
            # 选择对应的API和IP地址
            api = (
                self.agile.DianaApi1 if robot_name == "ROBOT1" else self.agile.DianaApi
            )
            ipAddress = self.agile.init[robot_name]["IP"]
            api.setCartImpeda(arrStiff, dblDamp, ipAddress)

            print(f"=== {robot_name}当前TCP阻抗参数 ===")
            return True
        except Exception as e:
            print(f"设置TCP阻抗参数失败: {str(e)}")
            return False

    def get_tcp_force(self):
        """获取转换后的TCP力信息"""
        try:
            api = (
                self.agile.DianaApi1
                if self.robot_name == "ROBOT1"
                else self.agile.DianaApi
            )

            dstMatrixPose = [0] * 6
            api.getTcpPoseByWorkPieceName(
                self.agile.init[self.robot_name]["WorkPieceName"],
                dstMatrixPose,
                self.agile.init[self.robot_name]["IP"],
            )

            src_force_torque = [
                0
            ] * 6  # [Fx_tool, Fy_tool, Fz_tool, Tx_tool, Ty_tool, Tz_tool]
            api.getTcpForce(src_force_torque, self.agile.init[self.robot_name]["IP"])

            # dst_force_torque = [0] * 6
            # srcMatrixPose = [0] * 6
            # api.poseTransform(src_force_torque, srcMatrixPose, dstMatrixPose, dst_force_torque)

            return src_force_torque

        except Exception as e:
            print(f"获取转换后的TCP力信息失败: {e}")
            return None

    def get_current_cartesian_pose(self):
        """获取机械臂当前笛卡尔位置"""
        print(f"\n=== 获取{self.robot_name}当前笛卡尔位置 ===")

        try:
            # 使用AGILE API获取当前TCP位置
            api = (
                self.agile.DianaApi1
                if self.robot_name == "ROBOT1"
                else self.agile.DianaApi
            )

            # 获取工件坐标系
            srcMatrixPose = [0] * 6
            api.getTcpPoseByWorkPieceName(
                self.agile.init[self.robot_name]["WorkPieceName"],
                srcMatrixPose,
                self.agile.init[self.robot_name]["IP"],
            )

            # 获取当前TCP位置
            poses = [0] * 6
            api.getTcpPos(poses, self.agile.init[self.robot_name]["IP"])

            # # 坐标转换
            # srcPose1 = [0] * 6
            # dstMatrixPose = [0] * 6
            # api.poseTransform(poses, dstMatrixPose, srcMatrixPose, srcPose1)

            # 角度转换
            c = poses[3:]
            api.axis2RPY(c)
            import math

            rx1 = math.degrees(c[0])
            ry1 = math.degrees(c[1])
            rz1 = math.degrees(c[2])

            # 转换为mm和度
            current_pose = [
                round(poses[0] * 1000, 2),  # x (mm)
                round(poses[1] * 1000, 2),  # y (mm)
                round(poses[2] * 1000, 2),  # z (mm)
                round(rx1, 2),  # rx (度)
                round(ry1, 2),  # ry (度)
                round(rz1, 2),  # rz (度)
            ]

            print(f"当前笛卡尔位置:")
            print(current_pose)

            return current_pose

        except Exception as e:
            print(f"获取笛卡尔位置失败: {e}")
            return None

    def getJacobiMatrix(self):
        try:
            api = (
                self.agile.DianaApi1
                if self.robot_name == "ROBOT1"
                else self.agile.DianaApi
            )
            matrix_jacobi = [0] * 6 * 7
            ipAddress = self.agile.init[self.robot_name]["IP"]
            api.getJacobiMatrix(matrix_jacobi, ipAddress)
            return matrix_jacobi
        except Exception as e:
            print(f"获取雅可比矩阵失败: {e}")
            return None

    def get_current_joint_angles(self):
        """获取机械臂当前关节角度"""
        print(f"\n=== 获取{self.robot_name}当前关节角度 ===")

        try:
            # 选择对应的API和IP地址
            api = (
                self.agile.DianaApi1
                if self.robot_name == "ROBOT1"
                else self.agile.DianaApi
            )
            ipAddress = self.agile.init[self.robot_name]["IP"]
            joint_pos = [0.0] * 7
            api.getJointPos(joint_pos, ipAddress)

            print(f"=== {self.robot_name}当前关节角度 ===")
            print(joint_pos)
            for i, angle in enumerate(joint_pos):
                print(f"Joint {i+1}: {angle:.2f}")
            return joint_pos
        except Exception as e:
            print(f"获取关节角度失败: {str(e)}")

    def getJointAngularVel(self):
        """获取机械臂当前关节角速度"""
        try:
            api = (
                self.agile.DianaApi1
                if self.robot_name == "ROBOT1"
                else self.agile.DianaApi
            )
            jointAngularVel = [0.0] * 7
            ipAddress = self.agile.init[self.robot_name]["IP"]
            api.getJointAngularVel(jointAngularVel, ipAddress)
            return jointAngularVel
        except Exception as e:
            print(f"获取关节角速度失败: {str(e)}")
