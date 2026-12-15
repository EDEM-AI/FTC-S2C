"""
Threaded delta-action SpaceMouse teleoperation for DIANA/Agile arms.

Architecture:
- HID reader thread polls SpaceMouse and only updates latest action/buttons.
- Control thread maps SpaceMouse action to policy-style delta action semantics.
- Delta action is converted to a feedforward velocity and sent with speedL_ex.

This avoids coupling USB polling, printing, and DIANA SDK calls in one loop.
It still depends on DIANA SDK speedL_ex behavior; if SDK calls block longer
than the control period, the script reports overruns.
"""

import argparse
import gc
import math
import os
import threading
import time
from dataclasses import dataclass, field

import numpy as np

from Function0603 import AGILE_Instruction, Initialize
from franka_env.spacemouse import pyspacemouse
from pgc_gripper.pgc_control import GripperController


@dataclass
class TeleopState:
    action: np.ndarray = field(default_factory=lambda: np.zeros(6, dtype=np.float64))
    buttons: list = field(default_factory=lambda: [0, 0])
    last_input_time: float = 0.0
    stop: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


@dataclass
class GripperState:
    controller: GripperController | None = None
    is_open: bool = True
    busy: bool = False
    lock: threading.Lock = field(default_factory=threading.Lock)


def spacemouse_to_action(state):
    if not state:
        return np.zeros(6, dtype=np.float64), [0, 0]
    s = state[0]
    action = np.array(
        [-s.y, s.x, s.z, -s.roll, -s.pitch, -s.yaw],
        dtype=np.float64,
    )
    return action, list(s.buttons)


def resolve_gripper_port(robot_config, requested_port):
    candidates = []
    if requested_port:
        candidates.append(requested_port)
    usb_cfg = robot_config.get("USB", {})
    if usb_cfg.get("port"):
        candidates.append(usb_cfg["port"])
    candidates.extend(
        [
            "/dev/ttyUSB0",
            "/dev/serial/by-id/usb-FTDI_FT232R_USB_UART_BG02KCN8-if00-port0",
        ]
    )
    for port in candidates:
        if port and os.path.exists(port):
            return port
    return requested_port or usb_cfg.get("port") or "/dev/ttyUSB0"


def init_gripper(args, robot_config):
    if not args.enable_gripper:
        return GripperState()

    port = resolve_gripper_port(robot_config, args.gripper_port)
    gripper = GripperController(
        port_name=port, baud_rate=args.gripper_baud, gripper_id=args.gripper_id
    )
    if not gripper.connect():
        print(f"gripper connect failed on {port}; continuing without gripper")
        return GripperState()

    if args.gripper_init:
        try:
            gripper.initialize()
        except Exception as exc:
            print(f"gripper initialize failed: {exc}")

    gripper.set_gripper_parameters(force=args.gripper_force, speed=args.gripper_speed)
    status = gripper.get_status() or {}
    pos = status.get("position", args.gripper_open_position)
    is_open = pos >= (args.gripper_open_position + args.gripper_close_position) / 2
    print(
        "gripper enabled:",
        f"port={port}",
        f"pos={pos}",
        f"open={is_open}",
        f"force={status.get('force')}",
        f"speed={status.get('speed')}",
    )
    return GripperState(controller=gripper, is_open=is_open)


def command_gripper_async(gripper_state, open_position, close_position):
    with gripper_state.lock:
        if gripper_state.controller is None:
            return
        if gripper_state.busy:
            print("gripper busy; button press ignored")
            return
        target_open = not gripper_state.is_open
        gripper_state.busy = True

    def worker():
        try:
            if target_open:
                print(f"gripper opening to {open_position}")
                ok = gripper_state.controller.open_gripper(open_position=open_position)
            else:
                print(f"gripper closing to {close_position}")
                gripper_state.controller.gripper.set_target_position(
                    close_position,
                    gripper_state.controller.gripper_id,
                )
                ok = True
            with gripper_state.lock:
                if ok:
                    gripper_state.is_open = target_open
        except Exception as exc:
            print(f"gripper command failed: {exc}")
        finally:
            with gripper_state.lock:
                gripper_state.busy = False

    threading.Thread(target=worker, daemon=True).start()


def get_tcp_pose_axis(api, ip):
    pose = [0.0] * 6
    api.getTcpPos(pose, ip)
    return pose


def apply_payload_override(api, ip, robot_config):
    mass_scale = robot_config.get("PayloadMassScale")
    if mass_scale is None:
        return

    tcp_name = robot_config.get("TcpName")
    payload = [0.0] * 10
    if tcp_name:
        ret = api.getPayLoadByTcpName(tcp_name, payload, ip)
    else:
        ret = api.getActiveTcpPayload(payload, ip)
    if not ret:
        print(f"get payload returned: {ret}; payload override skipped")
        return

    original_mass = payload[0]
    payload[0] = original_mass * float(mass_scale)
    ret = api.setActiveTcpPayload(payload, ip)
    active = [0.0] * 10
    read_ret = api.getActiveTcpPayload(active, ip)
    print(
        "payload override:",
        f"mass {original_mass:.4f}kg -> {payload[0]:.4f}kg",
        f"scale={float(mass_scale):.3f}",
        f"ret={ret}",
        f"active_ret={read_ret}",
        f"active_mass={active[0]:.4f}kg",
    )


def stop_and_hold(api, ip, linear_acc, angular_acc, hold_s, command_hz, anchor_pose):
    dt = 1.0 / max(command_hz, 1.0)
    zero = [0.0] * 6
    acc = [linear_acc, angular_acc]

    # DIANA drifts if zero speedL is sent continuously. Use only a short stop
    # burst to cancel a previous nonzero velocity command.
    deadline = time.time() + hold_s
    while time.time() < deadline:
        api.speedL_ex(zero, acc, t=0.0, realiable=False, ipAddress=ip)
        time.sleep(dt)

    if not anchor_pose:
        return

    # Re-anchor the Cartesian servo target at the current TCP pose. This is
    # optional because a wrong payload/TCP can make impedance hold drift upward.
    try:
        pose = get_tcp_pose_axis(api, ip)
        for _ in range(5):
            api.servoL_ex(
                pose,
                t=0.02,
                ah_t=0.02,
                gain=300,
                scale=1000,
                realiable=False,
                ipAddress=ip,
            )
            time.sleep(0.02)
    except Exception as exc:
        print(f"hold pose anchor failed: {exc}")


def reader_loop(shared: TeleopState, poll_hz: float):
    pyspacemouse.open()
    dt = 1.0 / poll_hz
    try:
        while True:
            with shared.lock:
                if shared.stop:
                    break

            t0 = time.perf_counter()
            raw = pyspacemouse.read_all()
            action, buttons = spacemouse_to_action(raw)
            now = time.time()
            with shared.lock:
                shared.action = action
                shared.buttons = buttons
                shared.last_input_time = now

            elapsed = time.perf_counter() - t0
            time.sleep(max(0.0, dt - elapsed))
    finally:
        try:
            pyspacemouse.close()
        except Exception:
            pass


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--robot_name", choices=["ROBOT1", "ROBOT2"])
    parser.add_argument("--control-hz", type=float, default=50.0)
    parser.add_argument("--action-hz", type=float, default=10.0)
    parser.add_argument("--poll-hz", type=float, default=125.0)
    parser.add_argument(
        "--xyz-scale", type=float, default=0.008, help="m/action at full deflection"
    )
    parser.add_argument(
        "--rot-scale", type=float, default=0.06, help="rad/action at full deflection"
    )
    parser.add_argument(
        "--linear-speed",
        type=float,
        default=None,
        help="Deprecated override in m/s. If set, it overrides xyz-scale * action-hz.",
    )
    parser.add_argument(
        "--angular-speed",
        type=float,
        default=None,
        help="Deprecated override in rad/s. If set, it overrides rot-scale * action-hz.",
    )
    parser.add_argument("--lock-rotation", action="store_true", default=True)
    parser.add_argument("--unlock-rotation", dest="lock_rotation", action="store_false")
    parser.add_argument("--linear-acc", type=float, default=0.25)
    parser.add_argument("--angular-acc", type=float, default=0.45)
    parser.add_argument(
        "--command-duration",
        type=float,
        default=0.0,
        help="Duration passed to DIANA speedL_ex. 0.0 keeps SDK default behavior.",
    )
    parser.add_argument("--deadband", type=float, default=0.03)
    parser.add_argument(
        "--filter-alpha",
        type=float,
        default=0.30,
        help="Low-pass filter coefficient for SpaceMouse action. 1.0 disables filtering.",
    )
    parser.add_argument("--watchdog-s", type=float, default=0.25)
    parser.add_argument("--stop-hold-s", type=float, default=0.04)
    parser.add_argument(
        "--idle-stop-cycles",
        type=int,
        default=1,
        help="Number of zero speedL cycles sent after nonzero motion before holding silently.",
    )
    parser.add_argument("--exit-anchor", action="store_true")
    parser.add_argument(
        "--exit-control-mode",
        choices=["keep", "position"],
        default="position",
        help="Control mode to use after stopping teleop.",
    )
    parser.add_argument("--print-every", type=int, default=30)
    parser.add_argument("--no-control-mode", action="store_true")
    parser.add_argument(
        "--payload-scale",
        type=float,
        default=1.0,
        help="Override PayloadMassScale from agile_config.json for this run.",
    )
    parser.add_argument("--disable-gc", action="store_true")
    parser.add_argument("--enable-gripper", action="store_true", default=True)
    parser.add_argument("--no-gripper", dest="enable_gripper", action="store_false")
    parser.add_argument("--gripper-port", default=None)
    parser.add_argument("--gripper-baud", type=int, default=115200)
    parser.add_argument("--gripper-id", type=lambda x: int(x, 0), default=0x01)
    parser.add_argument("--gripper-init", action="store_true")
    parser.add_argument("--gripper-force", type=int, default=50)
    parser.add_argument("--gripper-speed", type=int, default=80)
    parser.add_argument("--gripper-open-position", type=int, default=1000)
    parser.add_argument("--gripper-close-position", type=int, default=0)
    args = parser.parse_args()

    init, log_msg = Initialize.load_config("agile_config.json")
    agile = AGILE_Instruction(init, log_msg)

    print("Initializing DIANA SDK connection. No GoHome will be sent.")
    agile.initialize()

    api = agile.DianaApi1 if args.robot_name == "ROBOT1" else agile.DianaApi
    ip = init[args.robot_name]["IP"]
    robot_config = dict(init[args.robot_name])
    if args.payload_scale is not None:
        robot_config["PayloadMassScale"] = args.payload_scale
    apply_payload_override(api, ip, robot_config)
    if not args.no_control_mode:
        mode_enum = (
            agile.DianaApi1.mode_e
            if args.robot_name == "ROBOT1"
            else agile.DianaApi.mode_e
        )
        ret = api.changeControlMode(mode_enum.T_MODE_CART_IMPEDANCE, ip)
        print(f"changeControlMode(T_MODE_CART_IMPEDANCE) returned: {ret}")
    gripper_state = init_gripper(args, robot_config)

    print(f"robot: {args.robot_name}")
    linear_speed = (
        float(args.linear_speed)
        if args.linear_speed is not None
        else float(args.xyz_scale) * float(args.action_hz)
    )
    angular_speed = (
        float(args.angular_speed)
        if args.angular_speed is not None
        else float(args.rot_scale) * float(args.action_hz)
    )
    print(
        f"threaded delta-action speed teleop: control={args.control_hz:g}Hz, "
        f"action={args.action_hz:g}Hz, poll={args.poll_hz:g}Hz, "
        f"xyz_scale={args.xyz_scale:g}m/action, rot_scale={args.rot_scale:g}rad/action, "
        f"linear={linear_speed:g}m/s, angular={angular_speed:g}rad/s, "
        f"lock_rotation={args.lock_rotation}"
    )
    print("Move SpaceMouse to teleoperate. Press RIGHT button to exit.")
    if args.enable_gripper:
        print("Press LEFT SpaceMouse button to toggle gripper open/close.")
    if input("Type y to start teleoperation: ").strip().lower() != "y":
        print("Cancelled.")
        return

    if args.disable_gc:
        gc.disable()
        print("Python GC disabled during teleop.")

    shared = TeleopState(last_input_time=time.time())
    reader = threading.Thread(
        target=reader_loop, args=(shared, args.poll_hz), daemon=True
    )
    reader.start()

    dt = 1.0 / args.control_hz
    step = 0
    overruns = 0
    max_sdk_ms = 0.0
    max_loop_ms = 0.0
    max_action_age_ms = 0.0
    filtered_action = np.zeros(6, dtype=np.float64)
    was_moving = False
    idle_stop_remaining = 0
    sent_commands = 0
    skipped_idle = 0
    prev_left_button = 0
    next_tick = time.perf_counter()

    try:
        while True:
            loop_t0 = time.perf_counter()
            now_wall = time.time()
            with shared.lock:
                action = shared.action.copy()
                buttons = list(shared.buttons)
                last_input_time = shared.last_input_time
            action_age_ms = max(0.0, (now_wall - last_input_time) * 1000.0)
            max_action_age_ms = max(max_action_age_ms, action_age_ms)

            if len(buttons) > 1 and buttons[1] == 1:
                print("Right button pressed. Exiting.")
                break
            left_button = int(len(buttons) > 0 and buttons[0] == 1)
            if left_button and not prev_left_button:
                command_gripper_async(
                    gripper_state,
                    open_position=args.gripper_open_position,
                    close_position=args.gripper_close_position,
                )
            prev_left_button = left_button

            action[np.abs(action) < args.deadband] = 0.0
            if now_wall - last_input_time > args.watchdog_s:
                action[:] = 0.0
            if args.lock_rotation:
                action[3:6] = 0.0

            alpha = float(np.clip(args.filter_alpha, 0.0, 1.0))
            filtered_action = alpha * action + (1.0 - alpha) * filtered_action

            speed = np.zeros(6, dtype=np.float64)
            speed[:3] = filtered_action[:3] * linear_speed
            speed[3:] = filtered_action[3:] * angular_speed
            moving = bool(np.linalg.norm(speed) > 1e-5)
            if moving:
                idle_stop_remaining = max(args.idle_stop_cycles, 0)
            elif was_moving:
                idle_stop_remaining = max(args.idle_stop_cycles, 0)
            should_send = moving or idle_stop_remaining > 0

            sdk_t0 = time.perf_counter()
            if should_send:
                ret = api.speedL_ex(
                    speed.tolist(),
                    [args.linear_acc, args.angular_acc],
                    t=args.command_duration,
                    realiable=False,
                    ipAddress=ip,
                )
                sent_commands += 1
                if not moving and idle_stop_remaining > 0:
                    idle_stop_remaining -= 1
            else:
                ret = "hold"
                skipped_idle += 1
            sdk_ms = (time.perf_counter() - sdk_t0) * 1000.0
            max_sdk_ms = max(max_sdk_ms, sdk_ms)
            was_moving = moving

            step += 1
            elapsed = time.perf_counter() - loop_t0
            max_loop_ms = max(max_loop_ms, elapsed * 1000.0)
            next_tick += dt
            sleep_s = next_tick - time.perf_counter()
            if sleep_s < 0:
                overruns += 1
                next_tick = time.perf_counter()
                sleep_s = 0.0

            if step % max(args.print_every, 1) == 0:
                print(
                    "speed:",
                    np.round(speed, 4).tolist(),
                    "action:",
                    np.round(action, 3).tolist(),
                    "filtered:",
                    np.round(filtered_action, 3).tolist(),
                    "buttons:",
                    buttons,
                    "ret:",
                    ret,
                    "sdk_ms:",
                    round(sdk_ms, 2),
                    "max_sdk_ms:",
                    round(max_sdk_ms, 2),
                    "loop_ms:",
                    round(elapsed * 1000.0, 2),
                    "max_loop_ms:",
                    round(max_loop_ms, 2),
                    "age_ms:",
                    round(action_age_ms, 1),
                    "max_age_ms:",
                    round(max_action_age_ms, 1),
                    "overruns:",
                    overruns,
                    "sent:",
                    sent_commands,
                    "idle_hold:",
                    skipped_idle,
                )

            time.sleep(sleep_s)
    except KeyboardInterrupt:
        print("Interrupted.")
    finally:
        with shared.lock:
            shared.stop = True
        reader.join(timeout=1.0)
        try:
            stop_and_hold(
                api,
                ip,
                linear_acc=args.linear_acc,
                angular_acc=args.angular_acc,
                hold_s=args.stop_hold_s,
                command_hz=args.control_hz,
                anchor_pose=args.exit_anchor,
            )
        except Exception:
            pass
        if args.exit_control_mode == "position":
            try:
                mode_enum = (
                    agile.DianaApi1.mode_e
                    if args.robot_name == "ROBOT1"
                    else agile.DianaApi.mode_e
                )
                ret = api.changeControlMode(mode_enum.T_MODE_POSITION, ip)
                print(f"changeControlMode(T_MODE_POSITION) returned: {ret}")
            except Exception as exc:
                print(f"changeControlMode(T_MODE_POSITION) failed: {exc}")
        if args.disable_gc:
            gc.enable()
        if gripper_state.controller is not None:
            try:
                gripper_state.controller.disconnect()
            except Exception:
                pass
        print("Teleop stopped.")


if __name__ == "__main__":
    main()
