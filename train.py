"""Train RailCalibNet and select the best checkpoint on the fixed railway split."""

import argparse
import math
from pathlib import Path

import numpy as np
import torch
from tensorboardX import SummaryWriter
from tqdm import tqdm

from losses import CombinedLoss
from models.railcalibnet import clean_state_dict
from pipeline import (add_common_args, build_model, make_loader, positive_int, prepare_batch,
                      project_depth, setup_run)
from utils import residual_errors, to_rotation_matrix


def get_config():
    parser = add_common_args(argparse.ArgumentParser(description=__doc__), training=True)
    parser.add_argument("--checkpoints", default="checkpoints", help="Run output directory")
    parser.add_argument("--epochs", type=positive_int, default=100, help="Total epochs, including resume")
    parser.add_argument("--base_learning_rate", type=float, help="Initial Adam LR (default 1e-4)")
    parser.add_argument("--optimizer", choices=["adam"], default="adam")
    parser.add_argument("--log_frequency", type=positive_int, default=100)
    parser.add_argument("--val_sequences", nargs="+",
                        help="Use these training sequences for selection instead of the 1,141 test pairs")
    parser.add_argument("--multi_gpu", action="store_true", help="DataParallel on visible GPUs")
    init = parser.add_mutually_exclusive_group()
    init.add_argument("--weights", help="Initialize model only from a RailCalibNet checkpoint")
    init.add_argument("--resume", help="Continue training from a full checkpoint")
    init.add_argument("--no_pretrained", action="store_true", help="Disable ImageNet initialization")
    return parser


def restore_optimizer(optimizer, model, checkpoint):
    """Migrate the single Adam parameter group from models with unused branches."""
    if "optimizer" not in checkpoint or "epoch" not in checkpoint:
        raise ValueError("--resume needs a training checkpoint with optimizer and epoch. Use --weights instead.")
    saved = checkpoint["optimizer"]
    group, = saved["param_groups"]
    old_names = [key for key in checkpoint["state_dict"] if key.endswith((".weight", ".bias"))]
    if len(old_names) != len(group["params"]):
        raise ValueError("Cannot match checkpoint parameters to optimizer IDs")
    ids = clean_state_dict(dict(zip(old_names, group["params"])))
    group["params"] = [ids[name] for name, _ in model.named_parameters()]
    used = set(group["params"])
    saved["state"] = {key: state for key, state in saved["state"].items() if key in used}
    optimizer.load_state_dict(saved)


def save_checkpoint(state, path):
    # A failed write should leave the last complete checkpoint available.
    temporary = path.with_suffix(".tmp")
    try:
        torch.save(state, temporary)
        temporary.replace(path)
    finally:
        temporary.unlink(missing_ok=True)


def selection_metric(config):
    return "val_loss" if config.get("val_sequences") else "test_loss"


def update_best(models, state, eval_loss, best_loss, best_epoch):
    """Keep weights from the lowest sample-averaged evaluation loss, never the training loss."""
    if not math.isfinite(eval_loss):
        raise FloatingPointError("Non-finite evaluation loss")
    metric = selection_metric(state["config"])
    improved = eval_loss < best_loss
    if improved:
        best_loss, best_epoch = eval_loss, state["epoch"]
    state[metric] = eval_loss
    state.update(best_metric=metric, best_loss=best_loss, best_epoch=best_epoch)
    if improved:
        save_checkpoint(state, models / "best.tar")
        print(f"Saved {models / 'best.tar'} | epoch {best_epoch} | {metric}={best_loss:.8f}")
    return best_loss, best_epoch


def save_epoch(models, state, optimizer, train_loss, eval_loss, best_loss, best_epoch):
    state["train_loss"] = train_loss
    best_loss, best_epoch = update_best(models, state, eval_loss, best_loss, best_epoch)
    save_checkpoint({**state, "optimizer": optimizer.state_dict()}, models / "last.tar")
    print(f"Saved {models / 'last.tar'} | best epoch {best_epoch} | {state['best_metric']}={best_loss:.8f}")
    return best_loss, best_epoch


def run_epoch(model, loader, loss_fn, device, writer, epoch, log_frequency, optimizer=None,
              phase="Test"):
    training = optimizer is not None
    model.train(training)
    if training:
        phase = "Train"
    totals = torch.zeros(5, device=device)
    count = 0
    progress = tqdm(loader, desc=f"{phase} {epoch}", unit="batch")
    with torch.set_grad_enabled(training):
        for step, sample in enumerate(progress, 1):
            rgb, t, q, K, clouds = prepare_batch(sample, device)
            depth = project_depth(clouds, K, sample["image_size"], rgb.shape[-2:])
            if training:
                optimizer.zero_grad(set_to_none=True)
            pred_t, pred_q = model(rgb, depth)
            losses = loss_fn(t, q, pred_t, pred_q)
            loss = losses["total_loss"]
            if not torch.isfinite(loss):
                raise FloatingPointError(f"Non-finite loss in {phase}, epoch {epoch}, batch {step}")
            if training:
                loss.backward()
                optimizer.step()
            else:
                et, er = residual_errors(to_rotation_matrix(q, t), to_rotation_matrix(pred_q, pred_t))
                totals[3] += et.sum() / 3
                totals[4] += er.sum() / 3
            count += len(rgb)
            totals[:3] += torch.stack((loss, losses["transl_loss"], losses["rot_loss"])).detach() * len(rgb)
            if step % log_frequency == 0 or step == len(loader):
                running_loss = totals[0].item() / count
                progress.set_postfix(loss=f"{running_loss:.6f}")
                writer.add_scalar(f"{phase}/running_loss", running_loss, (epoch - 1) * len(loader) + step)

    labels = ["loss", "translation_loss", "rotation_loss"]
    if not training:
        labels += ["Et_cm", "Er_deg"]
    metrics = dict(zip(labels, (totals / count).tolist()))
    for key, value in metrics.items():
        writer.add_scalar(f"{phase}/{key}", value, epoch)
    print(f"{phase} {epoch}, {count} samples | " + " | ".join(f"{k}={v:.6f}" for k, v in metrics.items()))
    return metrics["loss"]


def main():
    opts = get_config().parse_args()
    device, checkpoint = setup_run(opts, opts.resume or opts.weights)
    config = checkpoint.get("config", {}) if opts.resume else {}
    if opts.batch_size is None:
        opts.batch_size = config.get("batch_size", 16)
    if opts.base_learning_rate is None:
        opts.base_learning_rate = config.get("base_learning_rate", 1e-4)
    if not 0 < opts.base_learning_rate < math.inf:
        raise ValueError("--base_learning_rate must be positive and finite")
    if opts.val_sequences is None:
        opts.val_sequences = config.get("val_sequences", [])
    if opts.multi_gpu and (device.type != "cuda" or device.index not in (None, 0)
                           or torch.cuda.device_count() < 2):
        raise ValueError("--multi_gpu requires --device cuda and at least two visible GPUs")

    train_loader = make_loader(opts, device, "train", val_sequences=opts.val_sequences)
    split = "val" if opts.val_sequences else "test"
    eval_loader = make_loader(opts, device, split, val_sequences=opts.val_sequences)
    metric = selection_metric(vars(opts))
    print(f"Selecting best.tar by lowest {metric} on {len(eval_loader.dataset)} pairs")
    model = build_model(opts, device, checkpoint)
    optimizer = torch.optim.Adam(model.parameters(), lr=opts.base_learning_rate, weight_decay=5e-6)
    start_epoch, best, best_epoch = 1, math.inf, 0
    if opts.resume:
        restore_optimizer(optimizer, model, checkpoint)
        start_epoch = checkpoint["epoch"] + 1
        if opts.val_sequences == config.get("val_sequences") and checkpoint.get("best_metric") == metric:
            best = checkpoint["best_loss"]
            best_epoch = checkpoint["best_epoch"]
        elif opts.val_sequences and opts.val_sequences == config.get("val_sequences"):
            # Older training checkpoints tracked only the validation loss.
            best = checkpoint.get("best_val_loss", best)
            best_epoch = checkpoint["epoch"] if math.isfinite(best) else 0
        print(f"Resuming at epoch {start_epoch}")
    del checkpoint
    if start_epoch > opts.epochs:
        print(f"Already completed {start_epoch - 1} epochs. Increase --epochs to continue.")
        return

    network = torch.nn.DataParallel(model) if opts.multi_gpu else model
    loss_fn = CombinedLoss()
    output = Path(opts.checkpoints)
    models = output / "models"
    models.mkdir(parents=True, exist_ok=True)
    with SummaryWriter(str(output / "log")) as writer:
        for epoch in range(start_epoch, opts.epochs + 1):
            # Epoch-local seeds also reproduce data shuffling on resume.
            torch.manual_seed(opts.random_seed + epoch)
            np.random.seed((opts.random_seed + epoch) % 2**32)
            # Keep the LR schedule actually used by the original train.py.
            lr = opts.base_learning_rate * math.exp((1 - epoch) * 0.04)
            for group in optimizer.param_groups:
                group["lr"] = lr
            writer.add_scalar("Train/lr", lr, epoch)
            train_loss = run_epoch(network, train_loader, loss_fn, device, writer, epoch,
                                   opts.log_frequency, optimizer)
            eval_loss = run_epoch(network, eval_loader, loss_fn, device, writer, epoch,
                                  opts.log_frequency, phase=split.capitalize())
            state = {"config": vars(opts), "epoch": epoch, "state_dict": model.state_dict(),
                     "eval_samples": len(eval_loader.dataset)}
            best, best_epoch = save_epoch(models, state, optimizer, train_loss, eval_loss,
                                          best, best_epoch)
            writer.flush()


if __name__ == "__main__":
    main()
