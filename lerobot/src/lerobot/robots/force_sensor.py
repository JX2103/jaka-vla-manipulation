#!/usr/bin/env python3
"""
General force sensor calibration and reading module for robots.

This module provides classes for interactive force sensor calibration
and real-time calibrated force reading in world coordinates.
"""

import os
import sys
import time
import numpy as np
from datetime import datetime
from typing import Optional, Tuple, Dict, Any, List

# Import robot library (assuming it's available)
try:
    print(str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/../../lib"))
    sys.path.append(str(os.path.dirname(os.path.dirname(os.path.abspath(__file__))) + "/../../lib"))
    from RobotLib import Robot
except ImportError:
    print("Warning: RobotLib not found. This module requires RobotLib for robot interaction.")
    Robot = None

# ==================== Utility Functions ====================

def skew(v: np.ndarray) -> np.ndarray:
    """Return the skew-symmetric matrix of vector v."""
    return np.array([[0, -v[2], v[1]],
                     [v[2], 0, -v[0]],
                     [-v[1], v[0], 0]], dtype=float)

def quat_to_rot_matrix(q: np.ndarray) -> np.ndarray:
    """
    Convert quaternion to rotation matrix.
    Input: q = [qw, qx, qy, qz]
    Output: R (3x3) - Rotation matrix from world to sensor coordinates.
    """
    qw, qx, qy, qz = q
    n = np.sqrt(qx*qx + qy*qy + qz*qz + qw*qw)
    if n == 0:
        raise ValueError("Zero norm quaternion")
    qw /= n; qx /= n; qy /= n; qz /= n

    xx = qx*qx; yy = qy*qy; zz = qz*qz
    xy = qx*qy; xz = qx*qz; yz = qy*qz
    xw = qx*qw; yw = qy*qw; zw = qz*qw

    # This is R_sensor_to_world
    R_sensor_to_world = np.array([
        [1 - 2*(yy+zz),     2*(xy - zw),     2*(xz + yw)],
        [    2*(xy + zw), 1 - 2*(xx+zz),     2*(yz - xw)],
        [    2*(xz - yw),     2*(yz + xw), 1 - 2*(xx+yy)]
    ], dtype=float)

    # Return R_world_to_sensor = R_sensor_to_world.T
    return R_sensor_to_world.T

# ==================== Calibration Algorithms ====================

def build_linear_system(samples: List[Dict], gravity: float = 9.80665) -> Tuple[np.ndarray, np.ndarray]:
    """
    Build linear system Ax = b for calibration.
    samples: list of dict with 'ft' (6,) and 'R' (3,3)
    Returns: A (6N x 10), b (6N)
    """
    N = len(samples)
    A_rows = []
    b_rows = []
    g_vec_world = np.array([0.0, 0.0, -gravity], dtype=float)

    for sample in samples:
        R = sample['R']

        # Gravity in sensor coordinates
        g_s = R.dot(g_vec_world)

        # Force equation: f = bf + m * g_s
        ft = sample['ft']
        f_meas = ft[:3]
        A_force = np.hstack([np.eye(3), np.zeros((3,3)), np.zeros((3,3)), g_s.reshape(3,1)])
        A_rows.append(A_force)
        b_rows.append(f_meas)

        # Torque equation: tau = bt - S(g_s) * p
        tau_meas = ft[3:]
        A_tau = np.hstack([np.zeros((3,3)), np.eye(3), -skew(g_s), np.zeros((3,1))])
        A_rows.append(A_tau)
        b_rows.append(tau_meas)

    A = np.vstack(A_rows)
    b = np.concatenate(b_rows)
    return A, b

def calibrate_force_sensor(samples: List[Dict], gravity: float = 9.80665) -> Dict:
    """
    Perform force sensor calibration.
    Returns: params dict with mass, com, bias_force, bias_torque, etc.
    """
    A, b = build_linear_system(samples, gravity)
    x, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)

    bf = x[0:3]
    bt = x[3:6]
    p_vec = x[6:9]
    m = x[9]

    if abs(m) < 1e-8:
        com = np.zeros(3)
        print("Warning: Estimated mass close to zero, CoM set to zero")
    else:
        com = p_vec / m

    res_norm = np.linalg.norm(A.dot(x) - b)

    params = {
        'mass': float(m),
        'com': com.astype(float),
        'bias_force': bf.astype(float),
        'bias_torque': bt.astype(float),
        'gravity': float(gravity),
        'residual_norm': float(res_norm),
        'num_samples': len(samples)
    }

    return params

def compensate_ft(raw_ft: np.ndarray, R: np.ndarray, params: Dict) -> np.ndarray:
    """
    Compensate raw force-torque data using calibration parameters.
    raw_ft: (6,) [fx,fy,fz,mx,my,mz]
    R: (3,3) rotation matrix (world to sensor)
    params: calibration parameters dict
    Returns: compensated ft (6,)
    """
    raw_ft = np.asarray(raw_ft).reshape(6,)
    f_raw = raw_ft[:3]
    tau_raw = raw_ft[3:]

    bf = params['bias_force']
    bt = params['bias_torque']
    m = params['mass']
    com = params['com']
    gravity = params['gravity']

    g_vec_world = np.array([0.0, 0.0, -gravity], dtype=float)
    g_s = R.dot(g_vec_world)

    f_grav = m * g_s
    tau_grav = np.cross(m * com, g_s)

    f_net = f_raw - (bf + f_grav)
    tau_net = tau_raw - (bt + tau_grav)

    return np.concatenate([f_net, tau_net])

# ==================== Base Force Sensor Class ====================

class ForceSensorBase:
    """
    Base class for force sensor operations.
    Handles robot connection and basic data acquisition.
    """

    def __init__(self, robot_ip: str = "192.168.11.3:50051",
                 component_type: int = 1,
                 tcp_to_ft_offset: Optional[np.ndarray] = None,
                 T_base_to_world: Optional[np.ndarray] = None):
        """
        Initialize force sensor base.
        robot_ip: robot IP address
        component_type: robot component (arm) type
        tcp_to_ft_offset: offset from TCP to force sensor [dx,dy,dz] in TCP coords (m)
        T_base_to_world: 4x4 transform from base to world coordinates
        """
        if Robot is None:
            raise ImportError("RobotLib required for force sensor operations")

        self.robot = Robot(robot_ip, "", "")
        self.component_type = component_type
        self.gravity = 9.80665

        # Default TCP to FT offset
        if tcp_to_ft_offset is None:
            self.tcp_to_ft_offset = np.array([0.0, 0.0, 0.0])
        else:
            self.tcp_to_ft_offset = np.array(tcp_to_ft_offset)

        # Default base to world transform (identity)
        if T_base_to_world is None:
            self.T_base_to_world = np.eye(4)
        else:
            self.T_base_to_world = np.array(T_base_to_world)

        # Initialize robot
        print("Initializing robot...")
        self.robot.set_arm_enable(self.component_type, 1)
        self.robot.set_arm_mode(self.component_type, 1)
        self.robot.set_arm_state(self.component_type, 0)
        print("Robot initialized")

    def get_current_ft_and_pose(self) -> Tuple[Optional[np.ndarray], Optional[np.ndarray]]:
        """
        Get current force-torque and pose.
        Returns: ft (6,), R_world_to_sensor (3,3)
        """
        # Get force-torque data
        success_ft, sensor_data = self.robot.get_force_sensor_data(self.component_type)
        if not success_ft:
            return None, None

        # Get TCP pose [x, y, z, qw, qx, qy, qz] in base coordinates
        success_pose, tcp_pose = self.robot.get_arm_end_pose(self.component_type)
        if not success_pose:
            return None, None

        # Parse data
        ft = np.array(sensor_data[:6], dtype=float)
        quat_b = np.array([tcp_pose[3], tcp_pose[4], tcp_pose[5], tcp_pose[6]], dtype=float)
        p_b = np.array(tcp_pose[:3])

        # Convert to rotation matrix (base to TCP)
        R_b_tcp = quat_to_rot_matrix(quat_b)  # This gives R_world_to_tcp since quat is from world

        # Transform to world coordinates
        p_w_tcp = self.T_base_to_world[:3,:3] @ p_b + self.T_base_to_world[:3,3]
        R_w_tcp = self.T_base_to_world[:3,:3] @ R_b_tcp

        # R from world to sensor (assuming sensor at TCP)
        R = R_w_tcp

        return ft, R

# ==================== Interactive Calibrator ====================

class InteractiveCalibrator(ForceSensorBase):
    """
    Interactive force sensor calibrator.
    Allows collecting samples in different poses and computing calibration parameters.
    """

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.samples = []
        self.params = None

    def collect_samples(self, num_samples_per_pose: int = 10, settle_time: float = 2.0) -> None:
        """Interactively collect calibration samples."""
        print("\nStarting data collection...")
        print("Move the robot to different static poses and press Enter to collect samples.")
        print(f"Samples per pose: {num_samples_per_pose}, settle time: {settle_time}s")
        print("Press Ctrl+C to stop.")

        sample_count = 0

        try:
            while True:
                input(f"\nMove to new pose and press Enter (current samples: {len(self.samples)}): ")
                print(f"Settling for {settle_time}s...")
                time.sleep(settle_time)

                pose_samples = []
                for i in range(num_samples_per_pose):
                    ft, R = self.get_current_ft_and_pose()
                    if ft is not None and R is not None:
                        sample = {'ft': ft, 'R': R, 'timestamp': time.time()}
                        pose_samples.append(sample)
                        sample_count += 1
                        print(f"  Sample {i+1}/{num_samples_per_pose}: Fx={ft[0]:>7.2f}")
                    else:
                        print(f"  Failed to get data for sample {i+1}")
                    time.sleep(0.1)

                self.samples.extend(pose_samples)
                print(f"Pose completed, added {len(pose_samples)} samples (total: {len(self.samples)})")

                if len(self.samples) >= 50:
                    print("Recommendation: 50+ samples collected, consider stopping for calibration")

        except (KeyboardInterrupt, EOFError):
            print(f"\nCollection stopped. Total samples: {len(self.samples)}")

    def perform_calibration(self) -> bool:
        """Compute calibration parameters from collected samples."""
        if len(self.samples) < 10:
            print(f"Error: Insufficient samples ({len(self.samples)}), need at least 10")
            return False

        print("Performing calibration...")
        try:
            self.params = calibrate_force_sensor(self.samples, self.gravity)

            print("\n" + "="*60)
            print("Calibration Results")
            print("="*60)
            print(f"Samples: {self.params['num_samples']}")
            print(f"Residual norm: {self.params['residual_norm']:.6g}")
            print(f"Gravity: {self.params['gravity']:.6g} m/s²")
            print(f"Mass: {self.params['mass']:.6g} kg")
            print(f"CoM (sensor coords): [{self.params['com'][0]:.6g}, {self.params['com'][1]:.6g}, {self.params['com'][2]:.6g}] m")
            print(f"Bias force: [{self.params['bias_force'][0]:.6g}, {self.params['bias_force'][1]:.6g}, {self.params['bias_force'][2]:.6g}] N")
            print(f"Bias torque: [{self.params['bias_torque'][0]:.6g}, {self.params['bias_torque'][1]:.6g}, {self.params['bias_torque'][2]:.6g}] N·m")
            print("="*60)

            return True
        except Exception as e:
            print(f"Calibration failed: {e}")
            return False

    def save_calibration(self, filename: Optional[str] = None) -> None:
        """Save calibration parameters to file."""
        if self.params is None:
            print("No calibration parameters to save")
            return

        if filename is None:
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
            filename = f"ft_calib_result_{timestamp}.npz"

        np.savez(filename,
                 mass=self.params['mass'],
                 com=self.params['com'],
                 bias_force=self.params['bias_force'],
                 bias_torque=self.params['bias_torque'],
                 gravity=self.params['gravity'],
                 residual_norm=self.params['residual_norm'],
                 num_samples=self.params['num_samples'],
                 tcp_to_ft_offset=self.tcp_to_ft_offset,
                 T_base_to_world=self.T_base_to_world)
        print(f"Calibration saved to {filename}")

# ==================== Real-Time Force Reader ====================

class RealTimeForceReader(ForceSensorBase):
    """
    Real-time calibrated force reader.
    Loads calibration parameters and provides world-coordinate force readings.
    """

    def __init__(self, calibration_file: str, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.load_calibration(calibration_file)

    def load_calibration(self, filename: str) -> None:
        """Load calibration parameters from file."""
        try:
            data = np.load(filename)
            self.params = {
                'mass': float(data['mass']),
                'com': np.array(data['com']),
                'bias_force': np.array(data['bias_force']),
                'bias_torque': np.array(data['bias_torque']),
                'gravity': float(data['gravity']),
                'residual_norm': float(data['residual_norm']),
                'num_samples': int(data['num_samples'])
            }
            if 'tcp_to_ft_offset' in data:
                self.tcp_to_ft_offset = np.array(data['tcp_to_ft_offset'])
            if 'T_base_to_world' in data:
                self.T_base_to_world = np.array(data['T_base_to_world'])
            print(f"Calibration loaded from {filename}")
        except Exception as e:
            raise ValueError(f"Failed to load calibration: {e}")

    def get_world_force(self) -> Optional[np.ndarray]:
        """
        Get real-time calibrated force-torque in world coordinates.
        Returns: ft_world (6,) [Fx,Fy,Fz,Mx,My,Mz]
        """
        ft, R = self.get_current_ft_and_pose()
        if ft is None or R is None:
            return None

        # Compensate in sensor coordinates
        ft_sensor = compensate_ft(ft, R, self.params)
        f_s = ft_sensor[:3]
        tau_s = ft_sensor[3:]

        # Transform to world coordinates
        R_s_to_w = R.T  # Since R is world to sensor, inverse is sensor to world
        f_w = R_s_to_w @ f_s
        tau_w = R_s_to_w @ tau_s

        return np.concatenate([f_w, tau_w])