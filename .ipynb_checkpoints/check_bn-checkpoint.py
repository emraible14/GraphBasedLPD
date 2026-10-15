"""
Check whether the validation spikes come from stale BatchNorm statistics.

For each run and checkpoint it computes the validation MSE (same validation set as in
lpd_training.py) three ways:

    stored      model.eval() with the BatchNorm running stats saved in the checkpoint
                (this is what the training log reports as "val")
    recal       model.eval() after re-estimating the BatchNorm stats as an exact average
                over --n_batches fresh training-distribution batches (weights unchanged)
    batchstats  model.train() under no_grad: every batch normalised with its own stats,
                i.e. what the network sees during training (depends on batch size)

and compares them with the training loss from the logs.

Reading the result
    recal << stored and recal ~ train loss  ->  stale BatchNorm stats; the weights are fine.
                                              Recalibrate before evaluating, no retraining.
    recal still >> train loss              ->  the weights themselves are unstable; retrain
                                              with the fixes (GroupNorm, lower max_lr, clipping).

Usage (from the project root, next to lpd_training.py)
-----
    python check_bn.py                                     # every run, final/resume weights
    python check_bn.py --runs 2d_glm_local 2d_gunet_local 3d_glm_shift
    python check_bn.py --weights all                       # final, best_val and resume of each run
    python check_bn.py --n_batches 50
"""
import argparse
import csv
import glob
import os
import sys
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import array_api_compat.torch as xp
import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.utils.data import DataLoader

sys.path.append(os.getcwd())

from lpd_training import (ALL_EXPERIMENTS, BATCH_SIZE, BLUR_KERNEL, N_IMGS_VAL, NOISE_INTERVAL,
                          SIGMA, build_model)
from analysis_lpd2 import SCANNERS, _newest, find_runs, parse_logs
from utils.dataset import RandomEllipsoids


# --------------------------------------------------------------------------- #
# Checkpoints
# --------------------------------------------------------------------------- #
def checkpoints(d, which):
    """[(kind, path)] for the requested checkpoint kinds that exist in run folder d."""
    final = _newest(d, "*_final_weights.pt", "*_final_results.pt")
    best = _newest(d, "*_best_val_weights.pt")
    resume = os.path.join(d, "resume.pt")
    resume = resume if os.path.exists(resume) else None
    if which == "all":
        found = [("final", final), ("best_val", best), ("resume", resume)]
    elif which == "best":
        found = [("best_val", best)]
    else:                                            # final, or resume if the run is still going
        if final and resume and os.path.getmtime(final) < os.path.getmtime(resume):
            final = None
        found = [("final", final)] if final else [("resume", resume)]
    return [(k, p) for k, p in found if p]


def load_state(path):
    state = torch.load(path, map_location="cpu", weights_only=False)
    epoch = None
    if isinstance(state, dict) and "model" in state and "optimizer" in state:      # resume.pt
        epoch, state = state.get("epoch", -1) + 1, state["model"]
    return state, epoch


# --------------------------------------------------------------------------- #
# BatchNorm handling and evaluation
# --------------------------------------------------------------------------- #
def bn_layers(model):
    return [m for m in model.modules() if isinstance(m, nn.modules.batchnorm._BatchNorm)]


@torch.no_grad()
def recalibrate_bn(model, batches, device):
    """Reset BatchNorm running stats and re-estimate them as an exact (cumulative) average over
    the given batches, in train mode. Weights are not touched."""
    bns = bn_layers(model)
    momenta = [m.momentum for m in bns]
    for m in bns:
        m.reset_running_stats()
        m.momentum = None                            # cumulative average instead of EMA
    model.train()
    for sino in batches:
        model(sino.to(device).float().unsqueeze(1))
    for m, mom in zip(bns, momenta):
        m.momentum = mom
    model.eval()


@torch.no_grad()
def val_mse(model, val_batches, device, train_mode=False):
    """Mean MSE over the validation batches (as in lpd_training.evaluate) and the worst batch."""
    model.train(train_mode)
    losses = []
    for sino, img in val_batches:
        out = model(sino.to(device).float().unsqueeze(1))
        losses.append(nn.functional.mse_loss(out.float(), img.to(device).float()).item())
    model.eval()
    return float(np.mean(losses)), float(np.max(losses))


def logged_losses(curves, epoch):
    """(train, val) from the logs at `epoch`, or at the last logged epoch."""
    if curves is None:
        return None, None, None
    ep = curves["epoch"]
    i = int(np.where(ep == epoch)[0][0]) if epoch is not None and epoch in ep else len(ep) - 1
    return float(curves["train"][i]), float(curves["val"][i]), int(ep[i])


def verdict(stored, recal, train):
    if train is None or not np.isfinite(recal):
        return "?"
    if recal <= 2.0 * train and stored > 2.0 * recal:
        return "stale BN stats -> recalibrate"
    if recal <= 2.0 * train:
        return "fine"
    if stored > 2.0 * recal:
        return "BN helps, but still above train"
    return "unstable weights?"


# --------------------------------------------------------------------------- #
# Main
# --------------------------------------------------------------------------- #
if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--runs", nargs="*", default=None, help="run folder names (default: all)")
    parser.add_argument("--weights", default="final", choices=["final", "best", "all"])
    parser.add_argument("--scan", default="SmallPET", choices=list(SCANNERS), help="training scanner")
    parser.add_argument("--n_batches", type=int, default=25, help="training batches for recalibration")
    parser.add_argument("--seed", type=int, default=0, help="training seed (val set uses seed + 1000)")
    parser.add_argument("--force_cpu", action="store_true")
    args = parser.parse_args()

    logger.remove(); logger.add(sys.stderr, level="WARNING")

    if args.force_cpu:
        device = torch.device("cpu")
    elif torch.cuda.is_available():
        device = torch.device("cuda")
    elif torch.backends.mps.is_available():
        device = torch.device("mps")
    else:
        device = torch.device("cpu")
    data_device = torch.device("cpu") if device.type == "mps" else device
    print(f"Using {device} (projector / data on {data_device})")

    scan_cls = SCANNERS[args.scan]
    scan = scan_cls(data_device)
    root = f"outputs/LPD/{scan_cls.__name__}_mrd{scan.MAX_RING_DIFFERENCE}"
    runs = find_runs(root, args.runs)
    if not runs:
        sys.exit(f"No matching run folders in {root}")
    norm_value = float(scan.proj.norm(xp, str(data_device))) ** 2

    # ---- data, generated once and reused for every model
    # validation set: identical to lpd_training.py (seed + 1000, fixed), so "stored" should
    # reproduce the logged val loss of that checkpoint's epoch
    val_set = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=N_IMGS_VAL,
                               noise_interval=NOISE_INTERVAL, kernel_size=BLUR_KERNEL,
                               sigma=SIGMA, seed=args.seed + 1000, fixed=True)
    print(f"Generating {N_IMGS_VAL} validation images...")
    val_batches = [(s.cpu(), i.cpu()) for s, _, i in DataLoader(val_set, batch_size=BATCH_SIZE)]
    # recalibration data: training distribution, separate seed (not the validation images)
    recal_set = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=args.n_batches * BATCH_SIZE,
                                 noise_interval=NOISE_INTERVAL, kernel_size=BLUR_KERNEL,
                                 sigma=SIGMA, seed=args.seed + 2000, fixed=True)
    print(f"Generating {args.n_batches} recalibration batches...")
    recal_batches = [s.cpu() for s, _, _ in DataLoader(recal_set, batch_size=BATCH_SIZE)]

    rows = []
    header = (f"\n{'run':26s} {'ckpt':9s} {'ep':>4s} {'#BN':>4s} | {'train(log)':>10s} {'val(log)':>10s} | "
              f"{'stored':>10s} {'recal':>10s} {'batchstat':>10s} | {'stored/recal':>12s}  verdict")
    print(header)
    print("-" * len(header))
    for name, exp, d in runs:
        curves = parse_logs(d)
        for kind, path in checkpoints(d, args.weights):
            model = None
            try:
                state, epoch = load_state(path)

                def fresh():
                    # a new model with the checkpoint's weights and stored BN stats
                    # (deepcopy fails: the model holds the projector, which references modules)
                    m = build_model(exp, scan, norm_value, device)
                    m.load_state_dict(state, strict=True)
                    return m.eval()

                model = fresh()
                n_bn = len(bn_layers(model))
                stored, stored_max = val_mse(model, val_batches, device)

                # train mode under no_grad still updates the running stats, so use a fresh copy
                model = fresh()
                batchstat, _ = val_mse(model, val_batches, device, train_mode=True)

                model = fresh()
                recalibrate_bn(model, recal_batches, device)
                recal, recal_max = val_mse(model, val_batches, device)

                tr_log, val_log, log_ep = logged_losses(curves, epoch)
                v = verdict(stored, recal, tr_log)
                ep_str = str(epoch) if epoch is not None else (f"~{log_ep}" if log_ep else "?")
                fmt = lambda x: f"{x:10.3e}" if x is not None else f"{'-':>10s}"
                print(f"{name:26s} {kind:9s} {ep_str:>4s} {n_bn:4d} | {fmt(tr_log)} {fmt(val_log)} | "
                      f"{stored:10.3e} {recal:10.3e} {batchstat:10.3e} | {stored / recal:12.1f}  {v}")
                rows.append(dict(run=name, checkpoint=kind, file=os.path.basename(path), epoch=epoch,
                                 n_batchnorm=n_bn, train_log=tr_log, val_log=val_log, log_epoch=log_ep,
                                 val_stored=stored, val_stored_worst_batch=stored_max,
                                 val_recal=recal, val_recal_worst_batch=recal_max,
                                 val_batchstats=batchstat, verdict=v))
            except Exception as e:
                print(f"{name:26s} {kind:9s} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
            finally:
                del model
                if device.type == "cuda":
                    torch.cuda.empty_cache()
                elif device.type == "mps":
                    torch.mps.empty_cache()

    out_dir = os.path.join(root, "analysis")
    os.makedirs(out_dir, exist_ok=True)
    out = os.path.join(out_dir, "check_bn.csv")
    if rows:
        with open(out, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nSaved {out}")
    print("\nNotes: 'val(log)' is the logged val loss at the checkpoint's epoch (resume.pt) or the last "
          "logged epoch; for resume.pt, 'stored' should match it. 'ep' with ~ means the checkpoint "
          "epoch is unknown (final/best files) and the last logged epoch is shown.")