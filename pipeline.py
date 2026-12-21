"""Dataset, projection and checkpoint handling for training."""

import argparse
import pickle
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader, Subset

from DatasetLidar import DEFAULT_DATA, RailwayDataset
from lidar_pro_package import lidar_pro
from models.railcalibnet import calib_net, clean_state_dict
from utils import merge_inputs


def positive_int(value):
    value = int(value)
    if value < 1:
        raise argparse.ArgumentTypeError("Expected a positive integer")
    return value


def add_common_args(parser, training=False):
    parser.add_argument("--data_root", "--base_path", default=DEFAULT_DATA)
    parser.add_argument("--device", default="auto", help="auto, cpu, cuda or cuda:N")
    parser.add_argument("--batch_size", type=positive_int, default=None if training else 1,
                        help="Batch size (train 16, test 1)")
    parser.add_argument("--num_worker", "--num_workers", type=int, default=8)
    parser.add_argument("--input_shape", type=positive_int, nargs=2, metavar=("HEIGHT", "WIDTH"),
                        help="Default: checkpoint shape or 540 960")
    parser.add_argument("--max_r", type=float, help="Maximum rotation per axis (degrees, default 5)")
    parser.add_argument("--max_t", type=float, help="Maximum translation per axis (metres, default 0.5)")
    parser.add_argument("--random_seed", type=int, help="Random seed (default 1203)")
    parser.add_argument("--limit_batches", type=positive_int, help="Smoke test: cap each split")
    parser.add_argument("--trusted_checkpoint", action="store_true",
                        help="Allow pickle objects in a trusted historical checkpoint")
    return parser


def setup_run(opts, path=None):
    device = torch.device(("cuda" if torch.cuda.is_available() else "cpu")
                          if opts.device == "auto" else opts.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable. Check the driver or pass --device cpu.")
    if opts.num_worker < 0:
        raise ValueError("--num_worker must be nonnegative")
    checkpoint = {}
    if path:
        if not Path(path).is_file():
            raise FileNotFoundError(f"Checkpoint not found: {path}")
        try:
            checkpoint = torch.load(path, map_location="cpu", weights_only=not opts.trusted_checkpoint)
        except pickle.UnpicklingError as exc:
            raise ValueError("Cannot load weights safely. For a trusted legacy file only, "
                             "retry with --trusted_checkpoint.") from exc
        if "state_dict" not in checkpoint:
            checkpoint = {"state_dict": checkpoint}
    config = checkpoint.get("config", {})
    if isinstance(config, argparse.Namespace):
        config = vars(config)
        checkpoint["config"] = config
    for key, default in (("input_shape", (540, 960)), ("max_r", 5.), ("max_t", .5),
                         ("random_seed", 1203)):
        if getattr(opts, key) is None:
            setattr(opts, key, config.get(key, default))
    opts.input_shape = tuple(opts.input_shape)
    if "input_shape" in config and tuple(config["input_shape"]) != opts.input_shape:
        raise ValueError("Input shape must match the checkpoint prediction head")
    if not 0 <= opts.random_seed < 2**32:
        raise ValueError("--random_seed must be in [0, 2**32)")
    torch.manual_seed(opts.random_seed)
    np.random.seed(opts.random_seed)
    backend = "CUDA extension" if device.type == "cuda" and lidar_pro.HAS_CUDA_EXTENSION else "PyTorch"
    print(f"Device: {device} | lidar_pro: {backend} | input H,W: {opts.input_shape} | "
          f"seed: {opts.random_seed} | ±{opts.max_r} deg, ±{opts.max_t} m")
    return device, checkpoint


def build_model(opts, device, checkpoint):
    pretrained = not checkpoint and not getattr(opts, "no_pretrained", False)
    model = calib_net(pretrained=pretrained, input_shape=opts.input_shape)
    if checkpoint:
        model.load_state_dict(clean_state_dict(checkpoint["state_dict"]), strict=True)
    return model.to(device)


def make_loader(opts, device, split, **kwargs):
    dataset = RailwayDataset(split=split, base_path=opts.data_root, input_shape=opts.input_shape,
                             max_r=opts.max_r, max_t=opts.max_t, seed=opts.random_seed, **kwargs)
    print(f"{split}: {len(dataset)} pairs")
    if opts.limit_batches:
        count = min(len(dataset), opts.limit_batches * opts.batch_size)
        dataset = Subset(dataset, range(count))
        print(f"  --limit_batches enabled, using {count} samples")
    return DataLoader(dataset, batch_size=opts.batch_size, shuffle=split == "train",
                      num_workers=opts.num_worker, collate_fn=merge_inputs,
                      pin_memory=device.type == "cuda")


def prepare_batch(sample, device):
    rgb, t, q, K = (sample[key].to(device, non_blocking=True)
                    for key in ("rgb", "tr_error", "rot_error", "KK"))
    clouds = [cloud.to(device, non_blocking=True) for cloud in sample["pc_rotated"]]
    return rgb, t, q, K, clouds


def project_depth(clouds, intrinsics, image_sizes, input_shape):
    """Project at native resolution first, then downsample like the original implementation."""
    depth_maps = []
    for points, K, (height, width) in zip(clouds, intrinsics, image_sizes):
        depth = lidar_pro.lidar_pro(points, K, 90., 2, width, height)
        depth_maps.append(F.interpolate(depth[None, None], input_shape, mode="bilinear",
                                        align_corners=False))
    return torch.cat(depth_maps, dim=0)
