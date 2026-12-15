"""
机械臂位置查询测试和根据末端执行器位姿走点
"""

import asyncio
import time
import logging
import argparse
from Function0603 import Initialize
from Function0603 import AGILE_Instruction
from agile_control import SimpleRobotController

logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)


def interactive_test(robot_name="ROBOT1"):
    """交互式测试程序"""
    print("=== 交互式位置查询测试 ===")

    controller = SimpleRobotController(robot_name)
    controller.initialize_robot()

    print("\n可用命令:")
    print(f"  q1 - 查询{robot_name}位置")
    print(f"  m1 - 移动{robot_name}到测试位置(笛卡尔空间)")
    print(f"  j1 - 移动{robot_name}到测试位置(关节空间)")
    print("  t1 - 获取转换后的TCP力信息")
    print("  g1 - 获取TCP阻抗参数")
    print("  jacobi - 获取雅可比矩阵")
    print("  v1 - 获取关节角速度")
    print("  s1 - 设置TCP阻抗参数")
    print("  home - 回到原点")
    print("  quit - 退出")

    while True:
        try:
            cmd = input("\n请输入命令: ").strip().lower()

            if cmd == "quit":
                break

            elif cmd == "q1":
                print(f"\n=== {robot_name} 位置信息 ===")
                cart = controller.get_current_cartesian_pose()
                joint = controller.get_current_joint_angles()
                print(f"笛卡尔: {cart}")
                print(f"关节(弧度): {joint}")
                import math

                joint_deg = [round(math.degrees(j), 2) for j in joint]
                print(f"关节(度): {joint_deg}")
                # time.sleep(0.1)

            elif cmd == "m1":
                start_time = time.time()
                controller.agile.MoveL([79.5, 719.4, 208.5, 0, 0, 106.04], robot_name)
                end_time = time.time()
                interval_ms = end_time - start_time
                print(f"执行耗时：{interval_ms:.3f} 秒")
                print("移动完成，当前位置:")
                cart = controller.get_current_cartesian_pose()
                print(f"笛卡尔: {cart}")

            elif cmd == "j1":
                start_time = time.time()
                controller.agile.MoveJ(
                    [
                        -0.38272804213632217,
                        1.4845341516647856,
                        1.205085978665271,
                        1.6962954183643912,
                        -1.1424320726185748,
                        -2.727345910820208,
                        2.8114036438236383,
                    ],
                    robot_name,
                )
                end_time = time.time()
                interval_ms = end_time - start_time
                print(f"执行耗时：{interval_ms:.3f} 秒")
                print("移动完成，当前位置:")
                cart = controller.get_current_cartesian_pose()
                print(f"笛卡尔: {cart}")

            elif cmd == "t1":
                print("获取转换后的TCP力信息...")
                force = controller.get_tcp_force()
                print(f"转换后的TCP力信息: {force}")

            elif cmd == "g1":
                arrStiff, dblDamp = controller.get_tcp_impeda(robot_name)
                print(f"TCP阻抗参数 - 刚度: {arrStiff}, 阻尼: {dblDamp}")

            elif cmd == "s1":
                print("设置TCP阻抗参数...")
                arrStiff = [3000, 3000, 3000, 2000, 2000, 2000]
                dblDamp = [0.7, 0.7, 0.7, 0.0, 0.0, 0.0]
                flag = controller.set_tcp_impeda(arrStiff, dblDamp)
                if flag:
                    print("设置完成")
                else:
                    print("设置失败")

            elif cmd == "jacobi":
                print("获取雅可比矩阵...")
                jacobi = controller.getJacobiMatrix()
                print(f"雅可比矩阵: {jacobi}")

            elif cmd == "v1":
                print("获取关节角速度...")
                joint_vel = controller.getJointAngularVel()
                print(f"关节角速度: {joint_vel}")

            elif cmd == "home":
                print("回到原点...")
                controller.agile.sync_GoHome(robot_name)
                print("回原点完成")

            else:
                print("未知命令")

        except KeyboardInterrupt:
            print("\n用户中断")
            break
        except Exception as e:
            print(f"执行错误: {e}")

    print("测试程序结束")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="机械臂位置查询测试程序")
    parser.add_argument(
        "robot_name",
        nargs="?",
        default="ROBOT2",
        help="机械臂名称，例如 ROBOT1 或 ROBOT2，默认 ROBOT2",
    )
    args = parser.parse_args()

    print("机械臂位置查询测试程序")
    interactive_test(args.robot_name)
