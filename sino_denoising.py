"""
Sinogram denoisers that match the first dual network (Xi_0) of the LPD experiments,
so their weights can be loaded into LPD as a pretrained first dual step.

Denoisers (same architecture as Xi_0 in lpd_training.py: c_in=1, c_out=1, linear output):
    2d       GLM-local, GUNet-local          -> 2d_glm_local, 2d_gunet_local, ctrl_unet3d_gunet_local
    3d       GLM-axial-shift, GUNet-axial-shift -> 3d_glm_shift, 3d_gunet_shift
    glm_wide GLM with c_hidden=64            -> 2d_glm64_local, 3d_glm64_shift

The saved weights are those of the bare network (GraphDual.net), so they load directly with
    lpd_model.dual_layers[0].net.load_state_dict(torch.load(path), strict=True)

Training matches lpd_training.py: GroupNorm in the graph networks, batch of 4 as two
micro-batches of 2 (gradient accumulation), float16 autocast + GradScaler with the loss in
float32, non-finite batches skipped, separate data seed (phantom pools) and training seed.

Usage
-----
    python sino_denoising.py --family 2d
    python sino_denoising.py --only gunet_shift glm_shift --seed 1
    python sino_denoising.py --family all --scan MicroPET --epochs 200
"""
import torch
import torch.nn as nn
import sys
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import gc
import math
import pickle
import traceback
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")
from dataclasses import dataclass
from utils.pooled_dataset import PooledEllipsoids, load_or_make_pool
import argparse
import numpy as np
from tqdm import tqdm


from loguru import logger

sys.path.append(os.getcwd())

import matplotlib.pyplot as plt
from utils.scanners import Scanner, SCANNERS, get_scan
from utils.sino_graph import build_graph, check_wrap, build_hierarchy
from utils.training_utils import init_logger, get_shepp_logan_sino, get_vram, seed_everything
from models.glm import GLMNetwork
from models.gunet import GUNet
from models.lpd import GraphDual
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_

# --------------------------------------------------------------------------- #
# Configuration -- must match lpd_training.py so the weights load into LPD's first dual
# --------------------------------------------------------------------------- #

# Architecture parameters
GLM_KERNEL, GLM_MODULES = 7, 3
GUNET_FEATURES, GUNET_KERNEL, GUNET_LEVELS, GUNET_MODULES = 32, 5, 3, 2
GUNET_CHECKPOINTING = True
NORM_GROUPS = 8              # Group size for GroupNorm (as lpd_training.py)
CACHED = False

# Training parameters
WEIGHT_DECAY: float = 1.0e-2
LEARNING_RATE: float = 1.0e-4
MAX_LR = 2 * LEARNING_RATE
MAX_GRAD_NORM: float = 1.0

# Dataset parameters
BATCH_SIZE: int = 4            # effective batch (one optimizer step)
ACCUM_STEPS: int = 2           # micro-batches per step -> micro-batch = BATCH_SIZE // ACCUM_STEPS
N_IMGS: int = 500
N_IMGS_VAL: int = 100
POOL_SIZE: int = 5000
# Noise and blur parameters
NOISE_INTERVAL: tuple = [0.1, 1.2]
BLUR_KERNEL: int = 5
SIGMA: float = 2.0
PHANTOM_BOX_MM: float = 80.0   # cube (mm) the random ellipsoids and Shepp-Logan are defined in
BLUR_SIGMA_MM: float = 0.7     # isotropic Gaussian blur (mm), as lpd_training.py


@dataclass(frozen=True)
class Denoiser:
    name: str
    model: str                  # "GLM" | "GUNet"
    graph_mode: str             # "local" | "axial" | "plane"
    axial: str = "shift"        # "shift" | "interleave" | "both"
    glm_hidden: int = 32


DENOISERS = {
    "glm": [
        Denoiser("glm_local", "GLM", "local"),
        Denoiser("glm_local_shift", "GLM", "axial", "shift"),
        Denoiser("glm_local_interleave", "GLM", "axial", "interleave"),
        Denoiser("glm_local_both", "GLM", "axial", "both"),
        Denoiser("glm_shift", "GLM", "plane", "shift"),
        Denoiser("glm_interleave", "GLM", "plane", "interleave"),
        Denoiser("glm_both", "GLM", "plane", "both"),

    ],
    "gunet": [
        Denoiser("gunet_local", "GUNet", "local"),
        Denoiser("gunet_local_shift", "GUNet", "axial", "shift"),
        Denoiser("gunet_local_interleave", "GUNet", "axial", "interleave"),
        Denoiser("gunet_local_both", "GUNet", "axial", "both"),
        Denoiser("gunet_shift", "GUNet", "plane", "shift"),
        Denoiser("gunet_interleave", "GUNet", "plane", "interleave"),
        Denoiser("gunet_both", "GUNet", "plane", "both"),
    ],
}
ALL_DENOISERS = {d.name: d for fam in DENOISERS.values() for d in fam}

@torch.no_grad()  # FIX: evaluation must not build an autograd graph
def denoise_single(model, sino):
    """Denoise one (R, V, P) sinogram -> (R, V, P)."""
    was_training = model.training
    model.eval()
    out = model(sino[None, None])[0, 0]   # FIX: (1, 1, R, V, P) in, [0, 0] out
    model.train(was_training)
    return out

def show_denoiser(img, x, x_noisy, x_pred, sino_slice, img_slice, num_epochs, output_path, n_imgs, sl_loss, running_loss, epoch_number, show=False):
    img = img.detach().float().cpu().numpy()
    x = x.detach().float().cpu().numpy()
    x_noisy = x_noisy.detach().float().cpu().numpy()
    x_pred = x_pred.detach().float().cpu().numpy()

    plt.figure(figsize=(15, 4))
    plt.suptitle(f'Model running loss: {running_loss:.6f}')

    plt.subplot(1, 4, 1)
    plt.imshow(img[:, img_slice, :], aspect='auto', cmap='bone')
    plt.title("Blurred Image")

    plt.subplot(1, 4, 2)
    plt.imshow(x[:, :, sino_slice], cmap='bone')
    plt.title("Clean")

    plt.subplot(1, 4, 3)
    plt.imshow(x_noisy[:, :, sino_slice], cmap='bone')
    plt.title("Noisy")

    plt.subplot(1, 4, 4)
    plt.imshow(x_pred[:, :, sino_slice], cmap='bone')
    plt.title(f'Denoised, loss: {sl_loss:.6f}')

    plt.tight_layout()
    if (show):
        plt.show()
    else:

        plt.savefig(f'{output_path}/epochs_{str(epoch_number+1)}_{str(num_epochs)}_nimgs_{str(n_imgs)}', dpi=300)
    plt.close()


def build_denoiser(exp: Denoiser, scan, device) -> GraphDual:
    """Same network as Xi_0 (i = 0, one input channel) in lpd_training.build_duals."""
    if exp.model == "GLM":
        graph = build_graph(scan, exp.graph_mode, exp.axial).to(device)
        logger.info(graph.summary())
        net = GLMNetwork(c_in=1, c_out=1, c_hidden=exp.glm_hidden,
                         kernel_size=GLM_KERNEL, num_modules=GLM_MODULES,
                         linear_head=True, final_activation=None,
                         cached=CACHED, norm_groups=NORM_GROUPS)
        return GraphDual(net, graph=graph).to(device)

    if exp.model == "GUNet":
        # local family keeps planes separate (2D analogue); axial family pools them too (3D analogue)
        hier = build_hierarchy(scan, levels=GUNET_LEVELS, mode=exp.graph_mode, axial=exp.axial,
                               pool_planes=(exp.graph_mode != "local")).to(device)
        logger.info(hier.summary())
        net = GUNet(in_channels=1, out_channels=1,
                    num_levels=GUNET_LEVELS, modules_per_block=GUNET_MODULES,
                    features_start=GUNET_FEATURES, kernel_size=GUNET_KERNEL,
                    final_activation=None, checkpointing=GUNET_CHECKPOINTING,
                    cached=CACHED, norm_groups=NORM_GROUPS)
        return GraphDual(net, hier=hier).to(device)

    raise ValueError(f"unknown denoiser model {exp.model!r}")


def train(exp: Denoiser, scan: Scanner, device, data_device, data_loader, val_loader, args):
    seed_everything(args.seed, device)
    num_epochs = args.epochs

    output_path = f"outputs/Denoiser/{scan.tag()}/{exp.name}_s{args.seed}"

    if not os.path.exists(output_path):
        os.makedirs(output_path)

    file_name = init_logger(output_path)
    weights_path = f"{output_path}/{file_name}_final_weights.pt"

    logger.info(f"Denoiser {exp} | epochs {num_epochs} | images {N_IMGS} | device {device}")
    logger.info(f"Wrap check (best should be ~adjacent_views): {check_wrap(scan)}")

    model = build_denoiser(exp, scan, device)

    logger.info(
        f"Model number of parameters: {sum(p.numel() for p in model.parameters()):,}"
    )

    # weight decay on >1D weights only (skip biases / norm / scalar alphas)
    decay, no_decay = [], []
    for name, param in model.named_parameters():
        if param.ndim <= 1:
            no_decay.append(param)
        else:
            decay.append(param)

    optimizer = torch.optim.AdamW([
        {'params': decay, 'weight_decay': WEIGHT_DECAY},
        {'params': no_decay, 'weight_decay': 0}
    ], lr=LEARNING_RATE)
    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,
                          max_lr=MAX_LR,
                          steps_per_epoch=math.ceil(len(data_loader) / ACCUM_STEPS),
                          epochs=num_epochs)


    loss_fn = nn.MSELoss()

    # float16 autocast + GradScaler only on CUDA; plain float32 on CPU
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    x_sl, x_noisy_sl, img_sl = get_shepp_logan_sino(scan, device, data_device, box_mm=PHANTOM_BOX_MM, sigma_mm=BLUR_SIGMA_MM)

    def eval_shepp_logan(epoch_number):
        x_pred_sl = denoise_single(model, x_noisy_sl)
        sl_loss = loss_fn(x_pred_sl, x_sl).item()
        logger.info(f"Shepp-Logan Loss: {sl_loss:.6f}")

        direct = (torch.as_tensor(scan.lor_desc.start_plane_index) == torch.as_tensor(scan.lor_desc.end_plane_index)).nonzero().flatten()
        sino_slice = int(direct[len(direct) // 2])          # central direct plane
        img_slice = scan.IMG_DEPTH // 2

        show_denoiser(img_sl,
                      x_sl,
                      x_noisy_sl,
                      x_pred_sl,
                      sino_slice, img_slice,
                      num_epochs, output_path, N_IMGS, sl_loss=sl_loss, running_loss=running_loss, epoch_number=epoch_number)
        return sl_loss

    @torch.no_grad()
    def val_loss():
        model.eval()
        total = 0.0
        for sino_noisy, sino_clean, _ in val_loader:
            pred = model(sino_noisy.to(device).float().unsqueeze(1)).squeeze(1)
            total += loss_fn(pred, sino_clean.to(device).float()).item()
        model.train()
        return total / len(val_loader)

    history = {k: [] for k in ("train_loss", "val_loss", "sl_loss")}
    min_val_loss = float('inf')
    stopped = False

    for epoch in tqdm(range(num_epochs)):
        data_loader.dataset.set_epoch(epoch)
        if device.type == "cuda":
            torch.cuda.reset_peak_memory_stats()

        model.train()
        running_loss = 0.0
        bad_batches, n_good = 0, 0

        logger.debug(
            f"{epoch + 1}/{num_epochs} - vram {get_vram()}"
        )

        optimizer.zero_grad(set_to_none=True)
        n_micro = len(data_loader)
        for k, data in enumerate(data_loader):
            sino_noisy, sino_clean, img = data              # each sino is (b, R, V, P)
            sino_noisy = sino_noisy.to(device).float().unsqueeze(1)    # sino -> (b, 1, R, V, P)
            sino_clean = sino_clean.to(device).float()

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                # Forward pass
                x_pred = model(sino_noisy)
            loss = loss_fn(x_pred.float().squeeze(1), sino_clean)       # loss in float32

            if torch.isfinite(loss):
                # gradients add up over the micro-batches; / ACCUM_STEPS -> mean over the full batch
                scaler.scale(loss / ACCUM_STEPS).backward()
                running_loss += loss.item()
                n_good += 1
            else:
                bad_batches += 1
            del x_pred, loss

            # one optimizer step per ACCUM_STEPS micro-batches (and at the end of the epoch)
            if (k + 1) % ACCUM_STEPS == 0 or k + 1 == n_micro:
                # Gradient norm clipping - unscale before clipping, so max_norm applies to the true gradients
                scaler.unscale_(optimizer)
                grad_norm = clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                # skip the scheduler step when the scaler skipped the optimizer step
                if not scale > scaler.get_scale():
                    lr_scheduler.step()
                if not torch.isfinite(grad_norm):
                    bad_batches += 1
                optimizer.zero_grad(set_to_none=True)

        running_loss /= max(n_good, 1)  # divide by n_good to ignore bad batches
        if bad_batches:
            logger.warning(f"Epoch {epoch + 1}: {bad_batches} non-finite batches skipped (loss scale {scaler.get_scale():.0f})")

        curr_val_loss = val_loss()
        if not np.isfinite(curr_val_loss):
            logger.error(f"Epoch {epoch + 1}: validation loss is {curr_val_loss}; stopping. "
                         f"No final weights written; best-val weights are from the last finite epochs.")
            stopped = True
            break
        history["train_loss"].append(running_loss)
        history["val_loss"].append(curr_val_loss)
        peak = f" | peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if device.type == "cuda" else ""
        logger.info(f"Epoch {epoch + 1}/{num_epochs} - train {running_loss:.3e} | val {curr_val_loss:.3e} {get_vram()}{peak}")
        if curr_val_loss < min_val_loss:
            min_val_loss = curr_val_loss
            # save the bare network (GraphDual.net) so it loads into lpd.dual_layers[0].net
            torch.save(model.net.state_dict(), f"{output_path}/{file_name}_best_val_weights.pt")

        if epoch % 5 == 0 or epoch == num_epochs - 1:
            history["sl_loss"].append((epoch, eval_shepp_logan(epoch)))

    if not stopped:
        logger.debug(f"Saving model - vram {get_vram()}")
        torch.save(model.net.state_dict(), weights_path)
        with open(f"{output_path}/{file_name}_metrics.pkl", "wb") as f:
            pickle.dump({"denoiser": exp.__dict__, "history": history, "best_val_loss": min_val_loss}, f)
        logger.info(f"Done. Best val loss {min_val_loss:.3e}")
    logger.debug(f"Finished - vram {get_vram()}")

    # clear memory
    del model, history
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="all", choices=["all", *DENOISERS])
    parser.add_argument("--only", nargs="+", default=None, choices=list(ALL_DENOISERS),
                        help="train these denoisers by name (overrides --family)")
    parser.add_argument("--scan", default='MicroPET', choices=list(SCANNERS))
    parser.add_argument("--slab_rings", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--force_cpu", action="store_true")
    args = parser.parse_args()

    try:
        # Check which device is available and set it accordingly
        if args.force_cpu:
            print(f"Using CPU (forced)...")
            device = torch.device("cpu")
        elif torch.cuda.is_available():
            device = torch.device("cuda")
            num_gpus = torch.cuda.device_count()
            print(f"Using CUDA with {num_gpus} GPU(s)...")
            torch.cuda.empty_cache()
        elif torch.backends.mps.is_available():
            device = torch.device("mps")
            print(f"Using MPS...")
            torch.mps.empty_cache()
        else:
            device = torch.device("cpu")
            print("Using CPU...")
    # If an error occurs, default to CPU
    except Exception as e:
        device = torch.device("cpu")
        print(f"Error initializing device: {e}. Defaulting to CPU.")

    data_device = torch.device("cpu") if device.type == "mps" else device # scanner, projector, dataset
    print(f"Using {device} (projector / data on {data_device})")

    scan = get_scan(args.scan, data_device, args.slab_rings)

    if args.only:
        denoisers = [ALL_DENOISERS[name] for name in args.only]
    elif args.family == "all":
        denoisers = list(ALL_DENOISERS.values())
    else:
        denoisers = DENOISERS[args.family]

    # build dataset -- same data settings and seeds as lpd_training.py
    train_pool = load_or_make_pool(f"data/pool_{scan.tag()}_box{PHANTOM_BOX_MM:g}mm_train_s{args.data_seed}.pt",
                                   POOL_SIZE, tuple(scan.proj.in_shape), seed=args.data_seed, voxel_size=scan.VOXEL_SIZE, box_mm=PHANTOM_BOX_MM)
    val_pool = load_or_make_pool(f"data/pool_{scan.tag()}_box{PHANTOM_BOX_MM:g}mm_val_s{args.data_seed}.pt",
                                 N_IMGS_VAL, tuple(scan.proj.in_shape), seed=args.data_seed + 1000, voxel_size=scan.VOXEL_SIZE, box_mm=PHANTOM_BOX_MM)

    synthetic_dataset = PooledEllipsoids(train_pool, scan.proj, data_device, N_IMGS, noise_interval=NOISE_INTERVAL,
                                         blur_sigma_mm=BLUR_SIGMA_MM, seed=args.seed)
    val_dataset = PooledEllipsoids(val_pool, scan.proj, data_device, N_IMGS_VAL, noise_interval=NOISE_INTERVAL,
                                   blur_sigma_mm=BLUR_SIGMA_MM, seed=args.seed + 1000, fixed=True)

    data_loader = DataLoader(synthetic_dataset, batch_size=BATCH_SIZE // ACCUM_STEPS, shuffle=False)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)

    for exp in denoisers:
        try:
            train(exp, scan, device, data_device, data_loader, val_loader, args)
        except Exception:
            logger.error(f"Denoiser {exp.name} failed:\n{traceback.format_exc()}")