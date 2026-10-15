"""
Where does an epoch's time go? Data generation vs. training vs. validation.

Measures, with the same settings as lpd_training.py:
  data   per sample: drawing the ellipsoid phantom (odl, mm cube + crop) and the rest
         (blur + projection + Poisson noise). The training AND validation sets are both
         regenerated every epoch, so both count.
  train  per batch: forward + backward + optimizer step (AMP on CUDA), on pre-generated
         batches so data generation is not included
  val    per batch: forward pass in eval mode
and extrapolates to one full epoch (N_IMGS training images, N_IMGS_VAL validation images).

With --data both (default) it times the original RandomEllipsoids AND the pooled dataset
(utils/pooled_dataset.py: phantoms drawn once, then augmentation + blur + projection + noise
per sample) and compares the epoch time and the 200-epoch estimate for each.
The pool is built (or loaded) at the same path lpd_training.py uses, so building it here
is not wasted: training reuses it.

Usage (from the project root, next to lpd_training.py)
-----
    python time_epoch.py                                      # both datasets, 2d_glm_local and 3d_unet3d
    python time_epoch.py --data pooled --pool_size 2000
    python time_epoch.py --only 2d_gunet_local 3d_gunet_shift --n_batches 10
    python time_epoch.py --data_only                          # skip the models
"""
import argparse
import os
import sys
import time
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")

import array_api_compat.torch as xp
import numpy as np
import torch
import torch.nn as nn
from loguru import logger

sys.path.append(os.getcwd())

from lpd_training import (ALL_EXPERIMENTS, BATCH_SIZE, BLUR_SIGMA_MM, LEARNING_RATE, N_IMGS, N_IMGS_VAL,
                          NOISE_INTERVAL, PHANTOM_BOX_MM, build_model)
from utils.dataset import RandomEllipsoids
from utils.pooled_dataset import PooledEllipsoids, load_or_make_pool
from utils.scanners import MiniPETScanner, SmallPETScanner


def sync(device):
    """Wait for the GPU so the timings are real (GPU calls are asynchronous)."""
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


def time_data(scan, data_device, n_samples, seed):
    """Per-sample time of phantom drawing vs. everything else in RandomEllipsoids.__getitem__."""
    ds = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=n_samples, noise_interval=NOISE_INTERVAL,
                          phantom_box_mm=PHANTOM_BOX_MM, blur_sigma_mm=BLUR_SIGMA_MM, seed=seed)
    ds[0]                                                    # warm-up (first projector call)
    t_phantom, t_total = [], []
    for i in range(n_samples):
        sync(data_device); t0 = time.perf_counter()
        ds.generate_3d_ellipsoids()
        sync(data_device); t1 = time.perf_counter()
        ds[i]                                                # full sample: phantom + blur + projection + noise
        sync(data_device); t2 = time.perf_counter()
        t_phantom.append(t1 - t0); t_total.append(t2 - t1)
    phantom, total = float(np.median(t_phantom)), float(np.median(t_total))
    return phantom, max(total - phantom, 0.0), total


def time_pooled(scan, data_device, n_samples, seed, pool_size, workers):
    """Pool build time (one-off) and per-sample time of PooledEllipsoids."""
    scan_tag = f"{type(scan).__name__}_mrd{scan.MAX_RING_DIFFERENCE}"
    path = f"data/pool_{scan_tag}_box{PHANTOM_BOX_MM:g}mm_train_s{seed}.pt"   # same path as lpd_training.py
    existed = os.path.exists(path)
    t0 = time.perf_counter()
    pool = load_or_make_pool(path, pool_size, tuple(scan.proj.in_shape), seed=seed, workers=workers,
                             voxel_size=scan.VOXEL_SIZE, box_mm=PHANTOM_BOX_MM)
    t_build = time.perf_counter() - t0
    ds = PooledEllipsoids(pool, scan.proj, data_device, n_samples, noise_interval=NOISE_INTERVAL,
                          blur_sigma_mm=BLUR_SIGMA_MM, seed=seed)
    ds[0]                                                    # warm-up
    times = []
    for i in range(n_samples):
        sync(data_device); t1 = time.perf_counter()
        ds[i]
        sync(data_device); times.append(time.perf_counter() - t1)
    return float(np.median(times)), t_build, existed, path


def time_model(exp, scan, norm_value, device, data_device, n_batches, seed):
    """Median time per training step and per validation batch, on pre-generated data."""
    ds = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=BATCH_SIZE * 2, noise_interval=NOISE_INTERVAL,
                          phantom_box_mm=PHANTOM_BOX_MM, blur_sigma_mm=BLUR_SIGMA_MM, seed=seed, fixed=True)
    samples = [ds[i] for i in range(BATCH_SIZE)]
    sino = torch.stack([s[0] for s in samples]).to(device).float().unsqueeze(1)
    img = torch.stack([s[2] for s in samples]).to(device).float()

    model = build_model(exp, scan, norm_value, device)
    opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = nn.MSELoss()

    def train_step():
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            loss = loss_fn(model(sino), img)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        nn.utils.clip_grad_norm_(model.parameters(), 5.0)
        scaler.step(opt); scaler.update()

    model.train()
    for _ in range(2):                                       # warm-up (cuDNN autotune, allocations)
        train_step()
    t_train = []
    for _ in range(n_batches):
        sync(device); t0 = time.perf_counter()
        train_step()
        sync(device); t_train.append(time.perf_counter() - t0)

    model.eval()
    t_val = []
    with torch.no_grad():
        model(sino)
        for _ in range(n_batches):
            sync(device); t0 = time.perf_counter()
            model(sino)
            sync(device); t_val.append(time.perf_counter() - t0)
    peak = torch.cuda.max_memory_allocated() / 1e9 if device.type == "cuda" else float("nan")
    del model, opt
    if device.type == "cuda":
        torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
    return float(np.median(t_train)), float(np.median(t_val)), peak


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--only", nargs="*", default=["2d_glm_local", "3d_unet3d"], choices=list(ALL_EXPERIMENTS))
    parser.add_argument("--scan", default="SmallPET", choices=["SmallPET", "MiniPET"])
    parser.add_argument("--n_samples", type=int, default=10, help="samples timed for data generation")
    parser.add_argument("--n_batches", type=int, default=5, help="batches timed per model")
    parser.add_argument("--data", default="both", choices=["random", "pooled", "both"],
                        help="which dataset(s) to time")
    parser.add_argument("--pool_size", type=int, default=2000, help="phantoms in the pool (as in training)")
    parser.add_argument("--workers", type=int, default=None, help="CPU workers for building the pool")
    parser.add_argument("--data_only", action="store_true")
    parser.add_argument("--seed", type=int, default=0)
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
    print(f"Using {device} (projector / data on {data_device}), batch {BATCH_SIZE}, "
          f"{N_IMGS} train + {N_IMGS_VAL} val images per epoch\n")

    scan = (SmallPETScanner if args.scan == "SmallPET" else MiniPETScanner)(data_device)

    n_per_epoch = N_IMGS + N_IMGS_VAL                        # both sets are regenerated every epoch
    data_epoch = {}

    # ---- data generation: original RandomEllipsoids
    if args.data in ("random", "both"):
        phantom, rest, per_sample = time_data(scan, data_device, args.n_samples, args.seed)
        data_epoch["random"] = per_sample * n_per_epoch
        print("RandomEllipsoids (median per sample)")
        print(f"  phantom (odl, mm cube + crop)    {phantom * 1e3:8.1f} ms  ({phantom / per_sample:5.1%})")
        print(f"  blur + projection + noise        {rest * 1e3:8.1f} ms  ({rest / per_sample:5.1%})")
        print(f"  total                            {per_sample * 1e3:8.1f} ms")
        print(f"  -> per epoch ({n_per_epoch} samples)     {data_epoch['random']:8.1f} s\n")

    # ---- data generation: pooled dataset
    if args.data in ("pooled", "both"):
        per_sample, t_build, existed, path = time_pooled(scan, data_device, args.n_samples, args.seed,
                                                         args.pool_size, args.workers)
        data_epoch["pooled"] = per_sample * n_per_epoch
        print(f"PooledEllipsoids (pool of {args.pool_size})")
        print(f"  pool {'loaded' if existed else 'built'} in {t_build:8.1f} s  "
              f"({'cached' if existed else 'one-off'}, {path})")
        print(f"  per sample (augment + blur + projection + noise) {per_sample * 1e3:8.2f} ms")
        print(f"  -> per epoch ({n_per_epoch} samples)     {data_epoch['pooled']:8.1f} s\n")

    if args.data_only:
        sys.exit(0)

    # ---- models
    norm_value = float(scan.proj.norm(xp, str(data_device))) ** 2
    steps = int(np.ceil(N_IMGS / BATCH_SIZE))
    val_batches = int(np.ceil(N_IMGS_VAL / BATCH_SIZE))
    print(f"{'experiment':26s} {'data':7s} {'train/step':>10s} {'val/batch':>10s} {'peak GB':>8s} | "
          f"{'data/ep':>8s} {'train/ep':>8s} {'val/ep':>8s} {'total/ep':>8s}  data share  200 epochs")
    for name in args.only:
        try:
            t_step, t_val, peak = time_model(ALL_EXPERIMENTS[name], scan, norm_value, device, data_device,
                                             args.n_batches, args.seed)
        except Exception as e:
            print(f"{name:26s} FAILED: {type(e).__name__}: {str(e).splitlines()[0][:120]}")
            continue
        train_ep, val_ep = t_step * steps, t_val * val_batches
        totals = {}
        for kind, d_ep in data_epoch.items():
            total = d_ep + train_ep + val_ep
            totals[kind] = total
            print(f"{name:26s} {kind:7s} {t_step:9.2f}s {t_val:9.2f}s {peak:8.2f} | {d_ep:7.0f}s {train_ep:7.0f}s "
                  f"{val_ep:7.0f}s {total:7.0f}s  {d_ep / total:9.0%}  {total * 200 / 3600:7.1f} h")
        if len(totals) == 2:
            print(f"{'':26s} -> pooled is {totals['random'] / totals['pooled']:.1f}x faster per epoch")

    print("\nNotes: Shepp-Logan evaluation and checkpoint saving are not included (small). "
          "The estimate assumes data generation and training run one after the other, as in "
          "lpd_training.py (DataLoader without workers).")