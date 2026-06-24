import numpy as np
from scipy.spatial.transform import Rotation as R

def pose_wxyz_to_matrix(pos, quat_wxyz):
    """
    将位置和 WXYZ 格式的四元数转换为 4x4 齐次变换矩阵。
    
    Args:
        pos (array-like): [x, y, z]
        quat_wxyz (array-like): [w, x, y, z]
    
    Returns:
        np.ndarray: 4x4 transformation matrix
    """
    pos = np.asarray(pos)
    quat_wxyz = np.asarray(quat_wxyz)
    
    # 转换为 scipy 使用的 XYZW 格式
    quat_xyzw = quat_wxyz[[1, 2, 3, 0]]
    
    # 构建旋转矩阵
    rot = R.from_quat(quat_xyzw).as_matrix()
    
    # 构建齐次矩阵
    T = np.eye(4)
    T[:3, :3] = rot
    T[:3, 3] = pos
    return T

def matrix_to_pose_wxyz(T):
    """
    从 4x4 齐次变换矩阵提取位置和 WXYZ 格式的四元数。
    
    Args:
        T (np.ndarray): 4x4 transformation matrix
    
    Returns:
        tuple: (pos, quat_wxyz) where
            pos = [x, y, z]
            quat_wxyz = [w, x, y, z]
    """
    T = np.asarray(T)
    pos = T[:3, 3]
    rot = R.from_matrix(T[:3, :3])
    quat_xyzw = rot.as_quat()          # [x, y, z, w]
    quat_wxyz = quat_xyzw[[3, 0, 1, 2]]  # -> [w, x, y, z]
    return pos, quat_wxyz

def pose_xyz_euler_to_xyz_wxyz(
    position, 
    euler_xyz
):
    """
    Convert position (xyz) and Euler angles (xyz order, radians) to:
    - position: [x, y, z]
    - orientation: [w, x, y, z] (scalar-first quaternion)

    Args:
        position: [x, y, z]
        euler_xyz: [roll, pitch, yaw] in radians, applied in 'xyz' intrinsic order

    Returns:
        dict with keys "position" and "orientation"
    """
    # Create rotation from Euler angles (xyz = roll, pitch, yaw)
    rot = R.from_euler("xyz", euler_xyz, degrees=False)
    quat_wxyz = rot.as_quat()  # scipy returns [x, y, z, w] by default!
    
    # Convert to [w, x, y, z]
    quat_wxyz = [quat_wxyz[3], quat_wxyz[0], quat_wxyz[1], quat_wxyz[2]]
    
    return np.concatenate([position,quat_wxyz])

def get_pose_in_base(pose_in_arm_base, T_base_to_arm):
    T_arm_to_flange = pose_wxyz_to_matrix(pose_in_arm_base[:3], pose_in_arm_base[3:])
    T_base_to_flange = T_base_to_arm @ T_arm_to_flange
    return matrix_to_pose_wxyz(T_base_to_flange)