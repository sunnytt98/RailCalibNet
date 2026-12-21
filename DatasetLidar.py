"""Railway RGB / calibrated LiDAR pairs (paper, Sections III-A and IV-A)."""

import csv
import math
from pathlib import Path

import mathutils
import numpy as np
import open3d as o3d
import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import Dataset
from torchvision import transforms

from utils import invert_pose, merge_inputs, quat2mat

DEFAULT_DATA = "data/cd_frame"
TEST_SEQUENCES = frozenset("8 17 20 26 28 30 31 32 33 35 39".split())
INTRINSICS = torch.tensor([
    [7346.0909801549, 0., 1904.2700214182],
    [0., 7346.9262890386, 1061.1803855291],
    [0., 0., 1.],
])


def read_perturbations(path, names, name_file=None):
    """Load poses by image name, including the original index-only CSV + name.txt."""
    with Path(path).open(newline="", encoding="utf-8-sig") as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != len(names):
        raise ValueError(f"{path}: expected {len(names)} poses, got {len(rows)}")
    if "name" in rows[0]:
        image_names = [row["name"] for row in rows]
    else:
        if not name_file:
            raise ValueError("An index-only CSV requires --rt_names with the original frame order")
        image_names = Path(name_file).read_text().splitlines()
        if [int(row["id"]) for row in rows] != list(range(len(rows))):
            raise ValueError(f"{path}: expected consecutive id values starting at zero")
    if len(image_names) != len(names) or set(image_names) != set(names):
        raise ValueError("CSV image names must match the selected split exactly, without duplicates")
    poses = {}
    for name, row in zip(image_names, rows):
        pose = [float(row[key]) for key in ("tx", "ty", "tz", "rx", "ry", "rz")]
        if not np.isfinite(pose).all():
            raise ValueError(f"{path}: non-finite pose for {name}")
        poses[name] = pose
    return poses


class RailwayDataset(Dataset):
    """An input cloud is T_gt @ P_aligned. The network predicts T_gt (wxyz, metres)."""

    def __init__(self, max_t=0.5, max_r=5.0, split="test", base_path=DEFAULT_DATA,
                 val_RT_file_path=None, *, input_shape=(540, 960), seed=1203,
                 val_sequences=(), rt_names=None, image_occlusion=0., point_dropout=0.):
        if split not in {"train", "val", "test"}:
            raise ValueError(f"Unknown split: {split}")
        if not (0 <= max_t < math.inf and 0 <= max_r < math.inf):
            raise ValueError("max_t and max_r must be finite and nonnegative")
        if not (0 <= image_occlusion < 1 and 0 <= point_dropout < 1):
            raise ValueError("Occlusion and point dropout ratios must be in [0, 1)")
        self.max_t, self.max_r = max_t, max_r
        self.split, self.seed = split, seed
        self.base_path = Path(base_path)
        self.input_shape = tuple(input_shape)
        self.image_occlusion, self.point_dropout = image_occlusion, point_dropout
        val_sequences = set(map(str, val_sequences))
        if not self.base_path.is_dir():
            raise FileNotFoundError(f"Dataset directory not found: {self.base_path}")
        files = {p.name for p in self.base_path.iterdir() if p.is_file()}
        images = [name for name in files if name.endswith(".jpg")]
        sequences = {name.split("_")[0] for name in images}
        invalid = val_sequences - (sequences - TEST_SEQUENCES)
        if invalid:
            raise ValueError(f"Validation sequences must belong to the training split: {invalid}")
        if split == "test":
            selected = TEST_SEQUENCES
        elif split == "val":
            selected = val_sequences
        else:
            selected = sequences - TEST_SEQUENCES - val_sequences
        self.all_files = sorted(name for name in images if name.split("_")[0] in selected)
        if not self.all_files:
            raise ValueError(f"Empty {split} split in {self.base_path}. Check data and --val_sequences")
        for name in self.all_files:
            cloud = self.cloud_name(name)
            if cloud not in files:
                raise FileNotFoundError(f"Missing calibrated cloud for {name}: {self.base_path / cloud}")

        self.val_RT = None
        if val_RT_file_path:
            if split == "train":
                raise ValueError("Training uses fresh random perturbations")
            path = Path(val_RT_file_path)
            if path.is_dir():
                path = path / f"{max_r:.2f}_{max_t:.2f}.csv"
            self.val_RT = read_perturbations(path, self.all_files, rt_names)
        elif rt_names:
            raise ValueError("--rt_names requires --rt_csv")
        self.jitter = transforms.ColorJitter(0.1, 0.1, 0.1)
        self.normalize = transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225])

    @staticmethod
    def cloud_name(image):
        return image[:-4] + "_calibed.pcd"

    def __len__(self):
        return len(self.all_files)

    def pose(self, idx):
        if self.val_RT is not None:
            # The historical csv stores the inverse of the applied perturbation.
            pose = self.val_RT[self.all_files[idx]]
            q, t = invert_pose(mathutils.Euler(pose[3:]), mathutils.Vector(pose[:3]))
            return torch.tensor(q), torch.tensor(t)

        # Independent of loader order and worker count for validation and testing.
        rng = np.random if self.split == "train" else np.random.default_rng([self.seed, idx])
        angles = np.deg2rad(rng.uniform(-self.max_r, self.max_r, 3))
        t = rng.uniform(-self.max_t, self.max_t, 3)
        q = mathutils.Euler(angles).to_quaternion()
        return torch.tensor(q), torch.tensor(t, dtype=torch.float32)

    def __getitem__(self, idx):
        name = self.all_files[idx]
        path = self.base_path / self.cloud_name(name)
        pcd = o3d.io.read_point_cloud(str(path), remove_nan_points=True, remove_infinite_points=True)
        points = torch.from_numpy(np.asarray(pcd.points, dtype=np.float32))
        if len(points) == 0:
            raise ValueError(f"Empty or unreadable point cloud: {path}")
        q, t = self.pose(idx)
        points = points @ quat2mat(q)[:3, :3].T + t
        if self.point_dropout:
            rng = np.random.default_rng([self.seed, idx, 1])
            keep = max(1, round(len(points) * (1 - self.point_dropout)))
            points = points[rng.choice(len(points), keep, replace=False)]

        with Image.open(self.base_path / name) as image:
            width, height = image.size
            if image.mode != "RGB":
                image = image.convert("RGB")
            if self.split == "train":
                if not self.image_occlusion:
                    # Sample bilinearly at pixel centres, like align_corners=False.
                    # Avoid full-resolution color jitter and a 4K float tensor.
                    out_h, out_w = self.input_shape
                    image = image.transform(
                        (out_w, out_h), Image.Transform.AFFINE,
                        (width / out_w, 0, 0, 0, height / out_h, 0),
                        resample=Image.Resampling.BILINEAR,
                    )
                image = self.jitter(image)
            rgb = transforms.functional.to_tensor(image)
        if self.image_occlusion:
            # Paper IV-E: mask 120 x 120 patches in the original camera image.
            rng = np.random.default_rng([self.seed, idx, 2])
            rows, cols = height // 120, width // 120
            count = round(rows * cols * self.image_occlusion)
            for patch in rng.choice(rows * cols, count, replace=False):
                row, col = divmod(patch, cols)
                rgb[:, row * 120:(row + 1) * 120, col * 120:(col + 1) * 120] = 0.
        # Keep the original evaluation and native-resolution occlusion protocol.
        if rgb.shape[-2:] != self.input_shape:
            rgb = F.interpolate(rgb[None], self.input_shape, mode="bilinear", align_corners=False)[0]
        return {"name": name, "rgb": self.normalize(rgb), "pc_rotated": points,
                "tr_error": t, "rot_error": q, "KK": INTRINSICS, "image_size": (height, width)}


# Retain the import used by the original scripts.
DatasetLidarCameraKittiOdometry = RailwayDataset
