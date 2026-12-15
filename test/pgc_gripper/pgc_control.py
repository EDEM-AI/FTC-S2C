import time
import logging
from pgc_gripper.pgc_sdk import PGCGrippers


class GripperController:
    def __init__(self, port_name, baud_rate=115200, gripper_id=0x01):
        """
        初始化夹爪控制器

        Args:
            port_name (str): 串口名称，如 'COM3' (Windows) 或 '/dev/ttyUSB0' (Linux)
            baud_rate (int): 波特率，默认115200
            gripper_id (int): 夹爪设备ID，默认0x01
        """
        self.gripper = PGCGrippers()
        self.port_name = port_name
        self.baud_rate = baud_rate
        self.gripper_id = gripper_id
        self.is_connected = False

    def connect(self):
        """连接夹爪设备"""
        try:
            ret = self.gripper.open(self.port_name, self.baud_rate)
            if ret == 0:
                self.is_connected = True
                logging.info(f"夹爪连接成功，端口: {self.port_name}")
                return True
            else:
                logging.error(f"夹爪连接失败，返回码: {ret}")
                return False
        except Exception as e:
            logging.error(f"连接夹爪时发生异常: {e}")
            return False

    def disconnect(self):
        """断开夹爪连接"""
        if self.is_connected:
            self.gripper.close()
            self.is_connected = False
            logging.info("夹爪连接已断开")

    def initialize(self):
        """初始化夹爪"""
        self.gripper.initialization(self.gripper_id)
        init_state = 0
        start_time = time.time()
        while init_state != 1:
            init_state = self.gripper.get_init_state(self.gripper_id)
            if time.time() - start_time > 10:
                raise TimeoutError("Left gripper initialization timeout")
            time.sleep(0.2)
        return init_state

    def set_gripper_parameters(self, force=50, speed=100):
        """
        设置夹爪参数

        Args:
            force (int): 夹持力度，范围通常为0-100
            speed (int): 运动速度，范围通常为0-100
        """
        if not self.is_connected:
            logging.error("夹爪未连接")
            return False

        try:
            self.gripper.set_target_force(force, self.gripper_id)
            self.gripper.set_target_speed(speed, self.gripper_id)
            logging.info(f"夹爪参数设置完成 - 力度: {force}, 速度: {speed}")
            return True
        except Exception as e:
            logging.error(f"设置夹爪参数时发生异常: {e}")
            return False

    def get_opening(self):
        return self.gripper.get_current_position(self.gripper_id) / 1000.0

    def open_gripper(self, open_position=1000):
        """
        打开夹爪

        Args:
            open_position (int): 打开位置，根据实际夹爪调整
        """
        if not self.is_connected:
            logging.error("夹爪未连接")
            return False

        try:
            self.gripper.set_target_position(open_position, self.gripper_id)
            logging.info(f"夹爪打开命令已发送，目标位置: {open_position}")

            # 等待动作完成
            self.wait_for_position(open_position, timeout=1.0)
            return True
        except Exception as e:
            logging.error(f"打开夹爪时发生异常: {e}")
            return False

    def close_gripper(self, close_position=0):
        """
        闭合夹爪

        Args:
            close_position (int): 闭合位置，根据实际夹爪调整
        """
        if not self.is_connected:
            logging.error("夹爪未连接")
            return False

        try:
            self.gripper.set_target_position(close_position, self.gripper_id)
            logging.info(f"夹爪闭合命令已发送，目标位置: {close_position}")

            # 等待动作完成
            self.wait_for_position(close_position, timeout=1.0)
            return True
        except Exception as e:
            logging.error(f"闭合夹爪时发生异常: {e}")
            return False

    def wait_for_position(self, target_position, timeout=10.0):
        """
        等待夹爪到达目标位置

        Args:
            target_position (int): 目标位置
            timeout (float): 超时时间（秒）
        """
        start_time = time.time()
        tolerance = 10  # 位置容差

        while time.time() - start_time < timeout:
            current_pos = self.gripper.get_current_position(self.gripper_id)
            if abs(current_pos - target_position) <= tolerance:
                logging.info(f"夹爪已到达目标位置: {current_pos}")
                return True

            logging.debug(f"当前位置: {current_pos}, 目标位置: {target_position}")
            time.sleep(0.1)

        logging.warning(f"夹爪移动超时，未在{timeout}秒内到达目标位置")
        return False

    def get_status(self):
        """获取夹爪状态信息"""
        if not self.is_connected:
            return None

        try:
            status = {
                "position": self.gripper.get_current_position(self.gripper_id),
                "force": self.gripper.get_current_target_force(self.gripper_id),
                "speed": self.gripper.get_current_target_speed(self.gripper_id),
                "init_state": self.gripper.get_init_state(self.gripper_id),
                "grip_state": self.gripper.get_grip_state(self.gripper_id),
            }
            return status
        except Exception as e:
            logging.error(f"获取夹爪状态时发生异常: {e}")
            return None

    def print_status(self):
        """打印当前夹爪状态"""
        status = self.get_status()
        if status:
            print("=== 夹爪状态 ===")
            print(f"当前位置: {status['position']}")
            print(f"目标力度: {status['force']}")
            print(f"目标速度: {status['speed']}")
            print(f"初始化状态: {status['init_state']}")
            print(f"夹持状态: {status['grip_state']}")
            print("================")


logging.basicConfig(
    level=logging.INFO, format="%(asctime)s - %(levelname)s - %(message)s"
)

gripper_controller = GripperController(
    port_name="/dev/ttyRightGripper", baud_rate=115200, gripper_id=0x01
)

# try:
#     # 连接夹爪
#     if not gripper_controller.connect():
#         logging.error("无法连接夹爪，程序退出")

#     # 初始化夹爪
#     if not gripper_controller.initialize():
#         logging.error("夹爪初始化失败")

#     # 设置夹爪参数
#     gripper_controller.set_gripper_parameters(force=50, speed=80)

#     # 打印初始状态
#     gripper_controller.print_status()

#     # 交互式控制循环
#     print("\n=== 夹爪交互控制程序 ===")
#     print("命令说明:")
#     print("  open [位置] - 打开夹爪到指定位置 (默认: 1000)")
#     print("  close [位置] - 闭合夹爪到指定位置 (默认: 0)")
#     print("  force [力度] - 设置夹持力度 (0-100)")
#     print("  speed [速度] - 设置运动速度 (0-100)")
#     print("  status - 显示当前状态")
#     print("  quit - 退出程序")
#     print("=======================")

#     while True:
#         try:
#             user_input = input("\n请输入命令: ").strip().split()
#             if not user_input:
#                 continue

#             command = user_input[0].lower()

#             if command == "quit" or command == "exit":
#                 print("退出程序")
#                 break

#             elif command == "open":
#                 position = int(user_input[1]) if len(user_input) > 1 else 1000
#                 print(f">>> 打开夹爪到位置: {position}")
#                 if gripper_controller.open_gripper(open_position=position):
#                     print("夹爪打开成功")
#                 gripper_controller.print_status()

#             elif command == "close":
#                 position = int(user_input[1]) if len(user_input) > 1 else 0
#                 print(f">>> 闭合夹爪到位置: {position}")
#                 if gripper_controller.close_gripper(close_position=position):
#                     print("夹爪闭合成功")
#                 gripper_controller.print_status()

#             elif command == "force":
#                 if len(user_input) > 1:
#                     force = int(user_input[1])
#                     print(f">>> 设置夹持力度: {force}")
#                     gripper_controller.set_gripper_parameters(force=force)
#                     gripper_controller.print_status()
#                 else:
#                     print("错误: 请指定力度值 (0-100)")

#             elif command == "speed":
#                 if len(user_input) > 1:
#                     speed = int(user_input[1])
#                     print(f">>> 设置运动速度: {speed}")
#                     gripper_controller.set_gripper_parameters(speed=speed)
#                     gripper_controller.print_status()
#                 else:
#                     print("错误: 请指定速度值 (0-100)")

#             elif command == "status":
#                 gripper_controller.print_status()

#             else:
#                 print("未知命令，请使用以下命令之一:")
#                 print("  open [位置], close [位置], force [力度], speed [速度], status, quit")

#         except ValueError:
#             print("错误: 参数必须是数字")
#         except IndexError:
#             print("错误: 参数不足")
#         except Exception as e:
#             print(f"执行命令时发生错误: {e}")

# except KeyboardInterrupt:
#     print("\n用户中断程序")
# except Exception as e:
#     logging.error(f"程序执行过程中发生异常: {e}")
# finally:
#     # 确保断开连接
#     gripper_controller.disconnect()
