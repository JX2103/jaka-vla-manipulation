import time

import jkrc
import pyspacemouse


import os

ROBOT_IP = os.environ.get("JAKA_ROBOT_IP", "<your-robot-ip>")

ABS = 0

FPS = 100
DT = 1.0 / FPS

SCALE_X = 2.0
SCALE_Y = 2.0
SCALE_Z = 2.0
SCALE_RX = 0.004
SCALE_RY = 0.004
SCALE_RZ = 0.004

STEP_NUM = 1
DEADZONE = 0.03
MAX_STEP_MM = 5.0

IO_EXTEND = 2
GRIPPER_ANALOG_INDEX = 3
CLOSE_GRIPPER_WIDTH = 100
OPEN_GRIPPER_WIDTH = 700


def apply_deadzone(value):
    return 0.0 if abs(value) < DEADZONE else value


def is_safe_step(start_pose, target_pose):
    dx = target_pose[0] - start_pose[0]
    dy = target_pose[1] - start_pose[1]
    dz = target_pose[2] - start_pose[2]
    step_mm = (dx * dx + dy * dy + dz * dz) ** 0.5
    if step_mm > MAX_STEP_MM:
        print(f"WARNING: step too large ({step_mm:.2f} mm > {MAX_STEP_MM:.2f} mm), skip servo_p")
        return False
    return True


def set_gripper(robot, gripper_state):
    width = CLOSE_GRIPPER_WIDTH if gripper_state == 0 else OPEN_GRIPPER_WIDTH
    ret = robot.set_analog_output(iotype=IO_EXTEND, index=GRIPPER_ANALOG_INDEX, value=width)
    errcode = ret[0] if isinstance(ret, (tuple, list)) else ret
    if errcode != 0:
        print("set gripper error:", ret)
    else:
        print(f"gripper: {gripper_state} width={width}")


def main():
    robot = jkrc.RC(ROBOT_IP)
    robot.login()
    robot.enable_robot()
    robot.servo_move_enable(True)

    if not pyspacemouse.open():
        raise RuntimeError("Failed to open SpaceMouse.")

    ret = robot.get_tcp_position()
    if ret[0] != 0:
        raise RuntimeError(f"get_tcp_position failed: {ret}")

    target_pose = list(ret[1])
    hold_pose = target_pose.copy()
    was_zero_input = True
    print("Initial TCP:", target_pose)
    print("Press Ctrl+C to stop.")

    last_pose = None
    gripper_state = 1
    last_button_state = 0
    try:
        while True:
            start = time.perf_counter()
            state = pyspacemouse.read()
            if state is None:
                time.sleep(DT)
                continue

            dx = apply_deadzone(state.x)
            dy = apply_deadzone(state.y)
            dz = apply_deadzone(state.z)
            drx = apply_deadzone(state.roll)
            dry = apply_deadzone(state.pitch)
            drz = apply_deadzone(-state.yaw)

            button_state = state.buttons[0] if getattr(state, "buttons", None) else 0
            if button_state and not last_button_state:
                gripper_state = 0 if gripper_state == 1 else 1
                set_gripper(robot, gripper_state)
            last_button_state = button_state

            is_zero_input = dx == dy == dz == drx == dry == drz == 0.0

            if last_pose is None:
                last_pose = robot.get_tcp_position()[1]
            should_send = True
            if is_zero_input:
                robot.servo_move_enable(False)  
                should_send = False
            else:
                robot.servo_move_enable(True)  
                start_pose = last_pose.copy()
                target_pose = start_pose.copy()
                target_pose[0] += dx * SCALE_X
                target_pose[1] += dy * SCALE_Y
                target_pose[2] += dz * SCALE_Z
                target_pose[3] += drx * SCALE_RX
                target_pose[4] += dry * SCALE_RY
                target_pose[5] += drz * SCALE_RZ
                if is_safe_step(start_pose, target_pose):
                    last_pose = target_pose.copy()
                else:
                    target_pose = last_pose.copy()
                    should_send = False

            was_zero_input = is_zero_input

            # print("Target TCP:", target_pose)
            st = time.perf_counter()
            if should_send:
                ret = robot.servo_p(target_pose, ABS, STEP_NUM)
                if ret[0] != 0:
                    print("servo_p error:", ret)

            print("fps: ", 1 / (time.perf_counter() - st))
            elapsed = time.perf_counter() - start
            if elapsed < DT:
                time.sleep(DT - elapsed)
            

    except KeyboardInterrupt:
        print("Stopping...")
    finally:
        robot.servo_move_enable(False)
        robot.logout()
        pyspacemouse.close()
        print("Stopped.")


if __name__ == "__main__":
    main()
