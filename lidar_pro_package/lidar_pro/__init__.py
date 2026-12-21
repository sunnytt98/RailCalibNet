"""RailCalibNet LiDAR projection, with an optional CUDA kernel."""

import math
import warnings
from importlib import import_module

import torch

try:
    _cuda = import_module("._projection_cuda", __name__)
except ModuleNotFoundError:
    _cuda = None
except (ImportError, OSError) as exc:
    warnings.warn(f"Cannot load lidar_pro CUDA extension, using PyTorch: {exc}", RuntimeWarning)
    _cuda = None

HAS_CUDA_EXTENSION = _cuda is not None
DEPTH_SCALE = 80.0


def _project_torch(points, K, depth, radius, width, height):
    """Eq. (2) and nearest-depth z-buffer, shared by CPU and torch CUDA."""
    x, y, z = points.unbind(1)
    u = (K[0, 0] * x + K[0, 1] * y + K[0, 2] * z) / z
    v = (K[1, 0] * x + K[1, 1] * y + K[1, 2] * z) / z
    keep = ((z > 0) & (z <= depth) & torch.isfinite(z)
            & (u >= 0) & (u < width) & (v >= 0) & (v < height))
    u, v, z = u[keep].long(), v[keep].long(), z[keep]
    image = points.new_full((height * width,), math.inf)
    # Clamp the footprint at the image boundary. Duplicate indices reduce to
    # the same minimum. Split large clouds to bound temporary index storage.
    rx, ry = min(radius, width - 1), min(radius, height - 1)
    dx = torch.arange(-rx, rx + 1, device=points.device)
    dy = torch.arange(-ry, ry + 1, device=points.device)
    step = max(1, 2**21 // (dx.numel() * dy.numel()))
    for start in range(0, z.numel(), step):
        sl = slice(start, start + step)
        rows = (v[sl, None] + dy).clamp_(0, height - 1)
        cols = (u[sl, None] + dx).clamp_(0, width - 1)
        index = rows[:, :, None] * width + cols[:, None, :]
        values = z[sl, None, None].expand_as(index)
        image.scatter_reduce_(0, index.flatten(), values.flatten(), reduce="amin")
    return image.masked_fill_(image.isinf(), 0).view(height, width)


@torch.no_grad()
def _project(points, camera_in, depth, radius1, ww, hh, crop=False):
    if points.ndim != 2 or points.shape[1] != 3 or camera_in.shape != (3, 3):
        raise ValueError("Expected points [N, 3] and camera_in [3, 3]")
    if points.device != camera_in.device:
        raise ValueError("points and camera_in must be on the same device")
    if points.dtype not in (torch.float32, torch.float64) or points.dtype != camera_in.dtype:
        raise TypeError("points and camera_in must have matching float32 or float64 dtypes")
    if not all(isinstance(i, int) for i in (ww, hh, radius1)) or min(ww, hh) <= 0 or radius1 < 0:
        raise ValueError("Expected integer width and height > 0 and integer radius1 >= 0")
    if not math.isfinite(depth) or depth <= 0:
        raise ValueError("depth must be finite and positive")
    if crop:
        points = points[(points[:, :2].abs() <= 3).all(dim=1)]
    if points.is_cuda and HAS_CUDA_EXTENSION:
        return _cuda.project(points.contiguous(), camera_in.contiguous(), depth, radius1, ww, hh)
    return _project_torch(points, camera_in, depth, radius1, ww, hh)


def lidar_pro(points, camera_in, depth=80.0, radius1=1, ww=1241, hh=376):
    """Project camera-frame XYZ [N,3] to [hh,ww] using pinhole K [3,3].

    Keep the nearest positive Z within the cutoff `depth` (metres) for each
    pixel of a square splat with radius `radius1`. Empty pixels are zero.
    Outputs use the original z/80 scale even when the cutoff is 90 metres.
    """
    return _project(points, camera_in, depth, radius1, ww, hh).div_(DEPTH_SCALE)


def points2img(points, camera_in, depth=80.0, radius1=1, ww=1241, hh=376):
    """Legacy projection limited to camera-frame |x|, |y| <= 3 metres."""
    return _project(points, camera_in, depth, radius1, ww, hh, crop=True).div_(DEPTH_SCALE)


def points2rgb(points, rgb_img, camera_in, depth=80.0, radius1=1, ww=1241, hh=376):
    """Overlay the nearest depths on a copy of an [H,W,3] RGB image (0–255)."""
    if rgb_img.shape != (hh, ww, 3) or rgb_img.device != points.device:
        raise ValueError("Expected rgb_img [hh, ww, 3] on the points device")
    z = _project(points, camera_in, depth, radius1, ww, hh)
    mask = z > 0
    # Legacy depth-to-HSV palette: one hue cycle per 128 metres.
    hue = z[mask].unsqueeze(-1) * (6.0 / 128.0)
    rgb = ((hue + z.new_tensor([0, 4, 2])).remainder(6).sub(3).abs() - 1).clamp_(0, 1)
    result = rgb_img.clone()
    result[mask] = (rgb * 255).to(rgb_img.dtype)
    return result


def _trilinear_weights(feats, points):
    if feats.ndim != 3 or feats.shape[1] != 8 or points.shape != (len(feats), 3):
        raise ValueError("Expected feats [N,8,F] and points [N,3]")
    if points.device != feats.device or points.dtype != feats.dtype:
        raise ValueError("feats and points must share device and dtype")
    u, v, w = ((points + 1) / 2).unbind(1)
    return torch.stack([a * b * c for a in (1 - u, u) for b in (1 - v, v)
                        for c in (1 - w, w)], dim=1).unsqueeze(-1)


def trilinear_interpolation_fw(feats, points):
    """Interpolate [N,8,F] vertex features at local coordinates in [-1,1]."""
    return (_trilinear_weights(feats, points) * feats).sum(dim=1)


def trilinear_interpolation_bw(dL_dfeat_interp, feats, points):
    """Legacy backward API returning gradients for the eight vertex features."""
    weights = _trilinear_weights(feats, points)
    if dL_dfeat_interp.shape != (feats.shape[0], feats.shape[2]):
        raise ValueError("Expected upstream gradient [N,F]")
    return weights * dL_dfeat_interp.unsqueeze(1)


points2img2 = lidar_pro
lidar_pro_points2img = points2img
lidar_pro_points2img2 = points2img2
lidar_pro_points2rgb = points2rgb

__all__ = [
    "HAS_CUDA_EXTENSION", "DEPTH_SCALE", "lidar_pro", "points2img", "points2img2",
    "points2rgb", "lidar_pro_points2img", "lidar_pro_points2img2", "lidar_pro_points2rgb",
    "trilinear_interpolation_fw", "trilinear_interpolation_bw",
]
