"""Evaluate one-pass calibration (Table VI) or iterative refinement (Table VIII)."""

import argparse

import torch
from tqdm import tqdm

from pipeline import (add_common_args, build_model, make_loader, positive_int, prepare_batch,
                      project_depth, setup_run)
from utils import residual_errors, to_rotation_matrix


def get_config():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__))
    parser.add_argument("--checkpoints", required=True, help="Path to a trained checkpoint")
    parser.add_argument("--iterations", type=positive_int, default=1, help="Refinement rounds, e.g. 3")
    parser.add_argument("--rt_csv", help="Original perturbation CSV (translation m, angles rad)")
    parser.add_argument("--rt_names", help="Frame names in historical CSV id order, one per line")
    parser.add_argument("--image_occlusion", type=float, default=0., help="120x120 patch ratio, e.g. 0.1")
    parser.add_argument("--point_dropout", type=float, default=0., help="Fraction of points to remove")
    return parser


def refine(model, rgb, clouds, K, image_sizes, iterations):
    """Successive inverses correct the input. Predictions compose in forward order."""
    prediction = None
    for step in range(iterations):
        depth = project_depth(clouds, K, image_sizes, rgb.shape[-2:])
        t, q = model(rgb, depth)
        update = to_rotation_matrix(q, t)
        prediction = update if prediction is None else prediction @ update
        yield prediction
        if step + 1 < iterations:
            # For row vectors, P_next = (P - t) @ R.
            clouds = [(points - shift) @ rotation for points, shift, rotation
                      in zip(clouds, t, update[:, :3, :3])]


def print_statistics(label, values, axes, unit):
    def report(name, column):
        std = column.std() if column.numel() > 1 else column.new_zeros(())
        print(f"{name:<17} {column.mean():.4f} / {column.median():.4f} / {std:.4f} {unit}")

    report(label, values.flatten())
    for axis, column in zip(axes, values.unbind(1)):
        report(f"  {axis}", column)


@torch.inference_mode()
def evaluate(model, loader, device, iterations):
    model.eval()
    errors = [[] for _ in range(iterations)]
    for sample in tqdm(loader, desc="Test", unit="batch"):
        rgb, t, q, K, clouds = prepare_batch(sample, device)
        target = to_rotation_matrix(q, t)
        for step, prediction in enumerate(refine(model, rgb, clouds, K, sample["image_size"], iterations)):
            translation, rotation = residual_errors(target, prediction)
            errors[step].append(torch.cat((translation, rotation), dim=1).cpu())

    for step, batches in enumerate(errors, start=1):
        values = torch.cat(batches)
        if not torch.isfinite(values).all():
            raise FloatingPointError("Non-finite evaluation errors")
        print(f"\nIteration {step} | {len(values)} frames | mean / median / std")
        print_statistics("Translation (Et)", values[:, :3], ("X", "Y", "Z"), "cm")
        print_statistics("Rotation (Er)", values[:, 3:], ("Roll", "Pitch", "Yaw"), "deg")


def main():
    opts = get_config().parse_args()
    device, checkpoint = setup_run(opts, opts.checkpoints)
    loader = make_loader(opts, device, "test", val_RT_file_path=opts.rt_csv, rt_names=opts.rt_names,
                         image_occlusion=opts.image_occlusion, point_dropout=opts.point_dropout)
    model = build_model(opts, device, checkpoint)
    del checkpoint
    evaluate(model, loader, device, opts.iterations)


if __name__ == "__main__":
    main()
