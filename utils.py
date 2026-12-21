# -------------------------------------------------------------------
# Copyright (C) 2020 Università degli studi di Milano-Bicocca, iralab
# Author: Daniele Cattaneo (d.cattaneo10@campus.unimib.it)
# Released under Creative Commons
# Attribution-NonCommercial-ShareAlike 4.0 International License.
# http://creativecommons.org/licenses/by-nc-sa/4.0/
# -------------------------------------------------------------------

# based on github.com/cattaneod/CMRNet/blob/master/utils.py
# based on https://github.com/LvXudong-HIT/LCCNet/utils.py
import mathutils
import torch
import torch.nn.functional as F
from torch.utils.data import default_collate


def invert_pose(R, T):
    """Convert a historical CSV pose to the applied perturbation (wxyz, metres)."""
    R = R.to_matrix()
    R.resize_4x4()
    T = mathutils.Matrix.Translation(T)
    RT = T @ R
    RT.invert_safe()
    T_GT, R_GT, _ = RT.decompose()
    return R_GT.normalized(), T_GT


def merge_inputs(queries):
    """Keep variable-length XYZ clouds and native image sizes as lists."""
    return {key: [item[key] for item in queries] if key in {"pc_rotated", "image_size", "name"}
            else default_collate([item[key] for item in queries]) for key in queries[0]}


def quat2mat(q):
    """Convert scalar-first quaternions [..., 4] to homogeneous rotations."""
    w, x, y, z = F.normalize(q, dim=-1).unbind(-1)
    zero, one = torch.zeros_like(w), torch.ones_like(w)
    entries = (
        1 - 2*(y*y + z*z), 2*(x*y - w*z), 2*(x*z + w*y), zero,
        2*(x*y + w*z), 1 - 2*(x*x + z*z), 2*(y*z - w*x), zero,
        2*(x*z - w*y), 2*(y*z + w*x), 1 - 2*(x*x + y*y), zero,
        zero, zero, zero, one,
    )
    return torch.stack(entries, dim=-1).reshape(*q.shape[:-1], 4, 4)


def to_rotation_matrix(R, T):
    """Homogeneous transform with rotation quaternion R and translation T."""
    matrix = quat2mat(R)
    matrix[..., :3, 3] = T
    return matrix


def inverse_transform(matrix):
    """SE(3) inverse for a single matrix or batch, without rounding the GT."""
    result = matrix.clone()
    rotation = matrix[..., :3, :3].transpose(-1, -2)
    result[..., :3, :3] = rotation
    result[..., :3, 3:] = -rotation @ matrix[..., :3, 3:]
    return result


def mat2xyzrpy(rotmatrix):
    """Original evaluation convention R = Rx(roll) Ry(pitch) Rz(yaw), in radians."""
    roll = torch.atan2(-rotmatrix[..., 1, 2], rotmatrix[..., 2, 2])
    pitch = torch.asin(rotmatrix[..., 0, 2].clamp(-1, 1))
    yaw = torch.atan2(-rotmatrix[..., 0, 1], rotmatrix[..., 0, 0])
    rpy = torch.stack((roll, pitch, yaw), dim=-1)
    return torch.cat((rotmatrix[..., :3, 3], rpy), dim=-1)


def residual_errors(target, prediction):
    """Equations (11)–(12). Absolute XYZ (cm) and roll/pitch/yaw (degrees)."""
    residual = inverse_transform(target) @ prediction
    errors = mat2xyzrpy(residual).abs()
    return errors[..., :3] * 100, torch.rad2deg(errors[..., 3:])
