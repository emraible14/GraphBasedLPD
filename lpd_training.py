"""
LPD experiments: UNet primal networks with UNet / GLM / GUNet dual networks.

Families (only the dual changes within a family):
    2d       UNet2D primal  +  UNet2D | GLM-local | GUNet-local
    3d       UNet3D primal  +  UNet3D | GLM-axial-shift | GUNet-axial-shift
    control  UNet3D primal  +  GUNet-local           (3D primal vs axial graph)
    glm_wide GLM with c_hidden=64, both families     (capacity vs structure)
    learned  UNet3D primal  +  GLM on a learned graph (sino_graph.build_learned_graph):
             one learned weight per edge type, per LPD iteration (models/glm.py LearnedEdgeWeights)
                 3d_glm_learn_loose  views +-8, plane pairs within 4 ring pitches      (Q1)
                 3d_glm_learn_geom   views +-8, plane pairs that share activity        (Q2)
                 3d_glm_learn_grid   MRD 0: views +-8, planes +-3, diagonals +-2 views (Q3)
                 3d_glm_learn_all    grid + long-range edges at 45 and 90 degrees, each both
                                     K-mapped (geometric window) and bin-to-bin (control)
             Loss = MSE + edge_l1 * sum over edge types (and LPD iterations) of weight / initial weight.

Usage
-----
    python lpd_training.py --smoke                      # 1 batch fwd/bwd per experiment, no training
    python lpd_training.py --family 2d                  # train one family
    python lpd_training.py --only 3d_gunet_shift        # train one experiment
    python lpd_training.py --family all --mrd 0         # direct planes only
    python lpd_training.py --only 3d_glm_learn_loose --edge_l1 1e-4 --epochs 20   # lambda sweep
    python lpd_training.py --only 3d_glm_learn_grid --scan MiniPETSlab
    python lpd_training.py --smoke --smoke_steps 5 --only 3d_glm_learn_loose 3d_glm_learn_loose_diag
                                                        # cost of the diagonal edges (time / memory per step)

Fine-tuning with detector gaps (any experiment; --freeze_edges keeps a learned graph fixed):
    python lpd_training.py --only 3d_glm_learn_all --scan MiniPET --seed 100 \\
        --init_weights outputs/LPD/MiniPETScanner_mrd0/3d_glm_learn_all_s100_elr20_l10/<file>_final_weights.pt \\
        --gap_mask data/gap_mask_minipet.pt --suffix _gaps --freeze_edges --epochs <N>
"""
import argparse
import gc
import math
import os
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")
import pickle
import sys
import time
import traceback
import warnings
warnings.filterwarnings("ignore", message="Sparse invariant checks")
from dataclasses import dataclass, replace

import array_api_compat.torch as xp
from functools import partial
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn as nn
from loguru import logger
from torch.nn.utils import clip_grad_norm_
from torch.utils.data import DataLoader
from tqdm import tqdm

sys.path.append(os.getcwd())

from models.glm import GLMNetwork, LearnedEdgeWeights
from models.gunet import GUNet
from models.lpd import LPD, GraphDual
from models.unet import UNet2D, UNet3D
from utils.dataset import RandomEllipsoids
from utils.pooled_dataset import PooledEllipsoids, load_or_make_pool
from utils.scanners import Scanner, SCANNERS, get_scan
from utils.sino_graph import build_graph, build_hierarchy, build_learned_graph, check_wrap
from utils.plane_coupling import diag_candidates, plane_candidates, window_matrices
from utils.training_utils import central_direct_plane, central_slice_metrics, get_shepp_logan_sino, get_vram, init_logger, seed_everything

# --------------------------------------------------------------------------- #
# Configuration
# --------------------------------------------------------------------------- #

# Architecture parameters
NUM_LPD_ITERATIONS: int = 3
UNET_FEATURES, UNET_KERNEL, UNET_LAYERS = 32, 3, 3
GLM_KERNEL, GLM_MODULES = 7, 3
GUNET_FEATURES, GUNET_KERNEL, GUNET_LEVELS, GUNET_MODULES = 32, 5, 3, 2
GUNET_CHECKPOINTING = True
CKPT_DUAL_ITERS = {"UNet2D": (), "UNet3D": (), "GLM": (), "GUNet": ()}
CKPT_PRIMAL_ITERS = {"UNet2D": (), "UNet3D": ()}
NORM_GROUPS = 8              # Group size for GroupNorm
CACHED = False
EDGE_LR_MULT = 20.0          # learned graphs: the edge weights (a few dozen log-weights) learn this many
                             # times faster than the networks; at the base rate Adam moves each log-weight
                             # by ~lr per step, too slow to switch edge types off
LEARNED_INIT_DEGREE = 3.0    # learned graphs: initial weight chosen so the mean weighted degree is ~3
                             # (about the local + shift graph), the same weight for every edge type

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
POOL_SIZE = 2000
PHANTOM_BOX_MM: float = 80.0   # cube (mm) the random ellipsoids and Shepp-Logan are defined in
BLUR_SIGMA_MM: float = 0.7     # isotropic Gaussian blur (mm); FWHM ≈ 1.65 mm, close to the MiniPET-II system resolution
# Noise and blur parameters
NOISE_INTERVAL: tuple = [0.1, 1.2]

@dataclass(frozen=True)
class Experiment:
    name: str
    primal: str                 # "UNet2D" | "UNet3D"
    dual: str                   # "UNet2D" | "UNet3D" | "GLM" | "GUNet"
    graph_mode: str = None      # graph duals: "local" | "axial"
    axial: str = "shift"
    glm_hidden: int = 32
    # learned graph (GLM only); None = hand-set graph from graph_mode / axial
    learn_graph: str = None     # plane candidates: "loose" | "geometric" | "grid" (MRD 0, adds diagonals)
    angular_range: int = 8      # angular edges: views 1..angular_range apart (same plane, same bin)
    plane_dz_pitch: float = 4.0 # plane edges: candidate pairs within this many ring pitches
    plane_threshold: float = 0.05   # geometric: plane coupling Cn >= threshold ...
    plane_min_frac: float = 0.5     # ... at >= this fraction of the bins
    diag_views: int = 0         # diagonal edges (other view AND other plane) up to this many views apart;
                                # loose / grid: the loose plane pairs, geometric: diagonally coupled pairs
    long_range_deg: tuple = ()  # long-range angular edges at these angles (degrees, same plane)
    long_range_kinds: tuple = ("K", "plain")   # "K": window-mapped messages, "plain": bin-to-bin
    edge_l1: float = 1e-5       # sparsity penalty weight per edge type (set from the lambda sweep; --edge_l1 overrides)


EXPERIMENTS = {
    "2d": [
        Experiment("2d_glm_local",    "UNet2D", "GLM",   "local"),
        Experiment("2d_gunet_local",  "UNet2D", "GUNet", "local"),
        Experiment("2d_unet2d",       "UNet2D", "UNet2D"),
    ],
    "3d": [
        Experiment("3d_glm_shift",    "UNet3D", "GLM",   "axial"),
        Experiment("3d_gunet_shift",  "UNet3D", "GUNet", "axial"),
        Experiment("3d_glm_inter",    "UNet3D", "GLM",   "axial",  "interleave"),
        Experiment("3d_gunet_inter",  "UNet3D", "GUNet", "axial",  "interleave"),
        Experiment("3d_unet3d",       "UNet3D", "UNet3D"),
    ],
    # "control": [
    #     Experiment("ctrl_unet3d_gunet_local", "UNet3D", "GUNet", "local"),
    # ],
    # "glm_wide": [
    #     Experiment("2d_glm64_local",  "UNet2D", "GLM", "local", glm_hidden=64),
    #     Experiment("3d_glm64_shift",  "UNet3D", "GLM", "axial", glm_hidden=64),
    # ],
    "learned": [
        # Experiment("3d_glm_learn_loose", "UNet3D", "GLM", "learned", learn_graph="loose"),
        # Experiment("3d_glm_learn_geom",  "UNet3D", "GLM", "learned", learn_graph="geometric"),
        # Experiment("3d_glm_learn_loose_diag", "UNet3D", "GLM", "learned", learn_graph="loose", diag_views=2),
        # Experiment("3d_glm_learn_geom_diag",  "UNet3D", "GLM", "learned", learn_graph="geometric", diag_views=2),
        # Experiment("3d_glm_learn_grid",  "UNet3D", "GLM", "learned", learn_graph="grid", plane_dz_pitch=3.0,
        #            diag_views=2),
        Experiment("3d_glm_learn_all",   "UNet3D", "GLM", "learned", learn_graph="grid", plane_dz_pitch=3.0,
                   diag_views=0, long_range_deg=(45, 90)),
    ],
}
ALL_EXPERIMENTS = {e.name: e for fam in EXPERIMENTS.values() for e in fam}

def show_lpd_reconstruction(img_clean, sino_noisy, recon, sino_plane, path, title):
    """Image-domain view: noisy input sinogram, LPD reconstruction, ground truth, error."""
    img_clean = np.squeeze(img_clean.detach().float().cpu().numpy())     # (W, D, H)
    recon = np.squeeze(recon.detach().float().cpu().numpy())             # (W, D, H)
    sino_noisy = np.squeeze(sino_noisy.detach().float().cpu().numpy())   # (R, V, P)
    d = img_clean.shape[1] // 2
    vmax = max(float(img_clean[:, d, :].max()), 1e-6)

    fig, axes = plt.subplots(1, 4, figsize=(16, 4))
    fig.suptitle(title)

    axes[0].imshow(sino_noisy[:, :, sino_plane], aspect='auto', cmap='bone')
    axes[0].set_title('Noisy sinogram (input)')

    axes[1].imshow(recon[:, d, :], cmap='bone', vmin=0, vmax=vmax)
    axes[1].set_title('LPD reconstruction')

    axes[2].imshow(img_clean[:, d, :], cmap='bone', vmin=0, vmax=vmax)
    axes[2].set_title('Ground truth')

    axes[3].imshow(np.abs(recon[:, d, :] - img_clean[:, d, :]), cmap='magma')
    axes[3].set_title('|error|')

    for ax in axes:
        ax.axis('off')
    plt.tight_layout()
    plt.savefig(path, dpi=200)
    plt.close(fig)



def dual_in_channels(i: int) -> int:
    """LPD dual input: [g, h] at i=0 -> 1 channel (g only); then [g, h_0..h_{i-1}, A f] -> i + 2."""
    return 1 if i == 0 else i + 2


def build_unets(kind: str, n_iter: int, in_channels, dual: bool) -> nn.ModuleList:
    # cls, norm = (UNet2D, nn.BatchNorm2d) if kind == "UNet2D" else (UNet3D, nn.BatchNorm3d)
    cls = UNet2D if kind == "UNet2D" else UNet3D
    norm = partial(nn.GroupNorm, 8)          # norm(c) -> GroupNorm(8 groups, c channels); works in 2D and 3D
    return nn.ModuleList([
        cls(in_channels=in_channels(i), out_channels=1, num_layers=UNET_LAYERS,
            features_start=UNET_FEATURES, kernel_size=UNET_KERNEL,
            activation=nn.ReLU, normalization=norm, dual=dual)
        for i in range(n_iter)
    ])


def build_duals(exp: Experiment, n_iter: int, scan, device) -> nn.ModuleList:
    if exp.dual in ("UNet2D", "UNet3D"):
        return build_unets(exp.dual, n_iter, dual_in_channels, dual=True)

    if exp.dual == "GLM":
        init_w = None
        if exp.learn_graph is None:
            graph = build_graph(scan, exp.graph_mode, exp.axial).to(device)
        else:
            # learned graph: candidate edges fixed here, their weights are learned in training
            pairs, info = plane_candidates(scan, exp.learn_graph, max_dz_pitch=exp.plane_dz_pitch,
                                           threshold=exp.plane_threshold, min_frac=exp.plane_min_frac)
            logger.info(info)
            diag_pairs = None
            if exp.diag_views > 0:
                diag_pairs, info = diag_candidates(scan, exp.learn_graph, exp.diag_views,
                                                   max_dz_pitch=exp.plane_dz_pitch, threshold=exp.plane_threshold,
                                                   min_frac=exp.plane_min_frac)
                logger.info(info)
            long_range = []
            if exp.long_range_deg:
                V = scan.proj.out_shape[1]
                for k in sorted({int(round(d / 180 * V)) for d in exp.long_range_deg}):
                    long_range.append((k, window_matrices(scan, k) if "K" in exp.long_range_kinds else None))
                logger.info(f"long-range edges: views {[k for k, _ in long_range]} apart "
                            f"({', '.join(f'{180 * k / V:.1f} deg' for k, _ in long_range)}), "
                            f"kinds {'+'.join(exp.long_range_kinds)}")
            graph = build_learned_graph(scan, exp.angular_range, pairs, diag_pairs=diag_pairs,
                                        long_range=long_range, long_range_kinds=exp.long_range_kinds).to(device)
            init_w = LEARNED_INIT_DEGREE * graph.num_nodes / graph.edge_index.size(1)
            logger.info(f"learned graph: {len(graph.type_keys)} edge types, initial weight {init_w:.4f}")
        logger.info(graph.summary())
        return nn.ModuleList([
            GraphDual(GLMNetwork(c_in=dual_in_channels(i), c_out=1, c_hidden=exp.glm_hidden,
                                 kernel_size=GLM_KERNEL, num_modules=GLM_MODULES,
                                 linear_head=True, final_activation=None,
                                 cached=CACHED, norm_groups=NORM_GROUPS,
                                 edge_weights=(LearnedEdgeWeights(graph.type_keys, init_w)
                                               if init_w is not None else None)),
                      graph=graph)
            for i in range(n_iter)
        ])

    if exp.dual == "GUNet":
        # local family keeps planes separate (2D analogue); axial family pools them too (3D analogue)
        hier = build_hierarchy(scan, levels=GUNET_LEVELS, mode=exp.graph_mode, axial=exp.axial,
                               pool_planes=(exp.graph_mode != "local")).to(device)
        logger.info(hier.summary())
        return nn.ModuleList([
            GraphDual(GUNet(in_channels=dual_in_channels(i), out_channels=1,
                            num_levels=GUNET_LEVELS, modules_per_block=GUNET_MODULES,
                            features_start=GUNET_FEATURES, kernel_size=GUNET_KERNEL,
                            final_activation=None, checkpointing=GUNET_CHECKPOINTING,
                            cached=CACHED, norm_groups=NORM_GROUPS),
                      hier=hier)
            for i in range(n_iter)
        ])

    raise ValueError(f"unknown dual model {exp.dual!r}")


def build_model(exp: Experiment, scan, norm_value: float, device) -> LPD:
    primal_layers = build_unets(exp.primal, NUM_LPD_ITERATIONS, lambda i: i + 1, dual=False)
    dual_layers = build_duals(exp, NUM_LPD_ITERATIONS, scan, device)

    model = LPD(
        n_iter=NUM_LPD_ITERATIONS,
        projector=scan.proj,
        primal_layers=primal_layers,
        dual_layers=dual_layers,
        normalization_value=norm_value,
        primal_3d=(exp.primal == "UNet3D"),
        dual_3d=(exp.dual != "UNet2D"),          # graph duals and UNet3D take (B, C, R, V, P)
        checkpoint_primal_iters=CKPT_PRIMAL_ITERS[exp.primal],
        checkpoint_dual_iters=((0, 1) if exp.glm_hidden == 64 else CKPT_DUAL_ITERS[exp.dual]),
    ).to(device)

    n = lambda m: sum(p.numel() for p in m.parameters())
    logger.info(f"Parameters - primal {n(primal_layers):,} | dual {n(dual_layers):,} | total {n(model):,}")
    return model


def edge_penalty(model: nn.Module):
    """Sum over the LPD iterations and edge types of learned weight / initial weight; None without learned graphs."""
    terms = [m.penalty() for m in model.modules() if isinstance(m, LearnedEdgeWeights)]
    return torch.stack(terms).sum() if terms else None


def edge_tables(model: LPD) -> list:
    """Learned edge weights of every LPD iteration: [{edge type: weight}, ...] (empty if none)."""
    return [d.net.edge_weights.table() for d in model.dual_layers
            if isinstance(getattr(d, "net", None), GLMNetwork) and d.net.edge_weights is not None]


def format_edges(tables: list) -> str:
    """One row per edge type, one column per LPD iteration (learned weight)."""
    if not tables:
        return ""
    lines = [f"{'edge type':>18} | " + " ".join(f"{'iter ' + str(i):>8}" for i in range(len(tables)))]
    for k in tables[0]:                       # order of build_learned_graph: views, planes, diagonals
        lines.append(f"{str(k):>18} | " + " ".join(f"{t[k]:>8.4f}" for t in tables))
    return "\n".join(lines)


def train(exp: Experiment, scan: Scanner, norm_value, device, data_device, train_loader, val_loader, args):
    seed_everything(args.seed, device)

    output_path = (f"outputs/LPD/{scan.tag()}/{exp.name}_s{args.seed}" + args.suffix
                   + ("_pre" if args.pretrained_dual0 else "")
                   + (f"_elr{args.edge_lr_mult:g}_l1{exp.edge_l1:g}" if exp.learn_graph is not None else "")
                   + (f"_diag{exp.diag_views}" if args.diag_views is not None and exp.learn_graph is not None else ""))
    # the folder may not exist yet (first run of a new experiment / fine-tune)
    if args.resume and os.path.isdir(output_path) and any(f.endswith("_metrics.pkl") for f in os.listdir(output_path)):
        print(f"{exp.name} already finished, skipping")
        return
    os.makedirs(output_path, exist_ok=True)

    file_name = init_logger(output_path)
    logger.info(f"Experiment {exp} | epochs {args.epochs} | images {N_IMGS} | device {device}")
    if exp.graph_mode is not None:
        logger.info(f"Wrap check (best should be ~adjacent_views): {check_wrap(scan)}")

    model = build_model(exp, scan, norm_value, device)

    if args.init_weights:
        model.load_state_dict(torch.load(args.init_weights, map_location=device), strict=True)
        logger.info(f"Fine-tuning from {args.init_weights}")
    gap_mask = None
    if args.gap_mask:
        gap_mask = torch.load(args.gap_mask).to(device).bool()             # (R, V)
        R, V = scan.proj.out_shape[:2]
        if tuple(gap_mask.shape) != (R, V):
            raise ValueError(f"gap mask {tuple(gap_mask.shape)} != sinogram {(R, V)}")
        logger.info(f"Gaps in {args.gap_prob:.0%} of training samples, all validation samples "
                    f"({100 * (1 - gap_mask.float().mean()):.1f}% of bins)")

    def add_gaps(sino, prob):
        """Zero the detector gaps in a fraction prob of the samples; sino (b, 1, R, V, P)."""
        if gap_mask is None:
            return sino
        use = torch.rand(sino.shape[0], device=sino.device) < prob
        gaps = (~gap_mask)[None, None, :, :, None] & use[:, None, None, None, None]
        return sino.masked_fill(gaps, 0.0)

    if args.pretrained_dual0:
        state = torch.load(args.pretrained_dual0, map_location=device)
        model.dual_layers[0].net.load_state_dict(state, strict=True)
        logger.info(f"Loaded pretrained Xi_0 from {args.pretrained_dual0}")


    # weight decay on >1D weights only (skip biases / norm / scalar alphas)
    # learned edge weights get their own group: no weight decay, EDGE_LR_MULT x the learning rate
    edge = [p for m in model.modules() if isinstance(m, LearnedEdgeWeights) for p in m.parameters()]
    edge_ids = {id(p) for p in edge}
    decay = [p for p in model.parameters() if p.ndim > 1]
    no_decay = [p for p in model.parameters() if p.ndim <= 1 and id(p) not in edge_ids]

    groups = [
        {'params': decay, 'weight_decay': WEIGHT_DECAY},
        {'params': no_decay, 'weight_decay': 0}
    ]
    max_lrs = [LEARNING_RATE, LEARNING_RATE] if args.init_weights else [MAX_LR, MAX_LR]
    if edge and args.freeze_edges:
        # keep the learned graph fixed (e.g. gap fine-tuning): no gradients, not in the optimizer
        for p in edge:
            p.requires_grad_(False)
        logger.info(f"Edge weights frozen ({sum(p.numel() for p in edge)} parameters)")
    elif edge:
        groups.append({'params': edge, 'weight_decay': 0})
        # fine-tuning lowers the edge learning rate like the networks' (LEARNING_RATE instead of MAX_LR)
        edge_max = (LEARNING_RATE if args.init_weights else MAX_LR) * args.edge_lr_mult
        max_lrs.append(edge_max)
        logger.info(f"Edge weights: {sum(p.numel() for p in edge)} parameters, "
                    f"learning rate x{args.edge_lr_mult:g} (max {edge_max:.1e})")
    optimizer = torch.optim.AdamW(groups, lr=LEARNING_RATE)
    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer,
                          max_lr=max_lrs,
                          steps_per_epoch=math.ceil(len(train_loader) / ACCUM_STEPS),
                          epochs=args.epochs)


    loss_fn = nn.MSELoss()

    # float16 autocast + GradScaler only on CUDA; plain float32 on CPU
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    _, x_noisy_sl, img_sl = get_shepp_logan_sino(scan, device, data_device, box_mm=PHANTOM_BOX_MM, sigma_mm=BLUR_SIGMA_MM)
    sino_plane = central_direct_plane(scan)

    @torch.no_grad()
    def evaluate():
        model.eval()
        loss = psnr = ssim = 0.0
        for sino, _, img in val_loader:
            img = img.to(device).float()
            out = model(add_gaps(sino.to(device).float().unsqueeze(1), 1.0))
            loss += loss_fn(out, img).item()
            p, s = central_slice_metrics(out, img)
            psnr += p; ssim += s
        model.train()
        n = len(val_loader)
        return loss / n, psnr / n, ssim / n

    @torch.no_grad()
    def shepp_logan(epoch):
        model.eval()
        out = model(x_noisy_sl[None, None])
        model.train()
        sl_loss = loss_fn(out[0], img_sl).item()
        logger.info(f"Shepp-Logan loss: {sl_loss:.6f}")
        show_lpd_reconstruction(img_sl, x_noisy_sl, out, sino_plane,
                                f"{output_path}/recon_epoch_{epoch + 1:03d}.png",
                                f"{exp.name} | epoch {epoch + 1}/{args.epochs} | SL loss {sl_loss:.4e}")
        if gap_mask is not None:                                  # same phantom, detector gaps zeroed
            sino_gaps = add_gaps(x_noisy_sl[None, None], 1.0)
            out_g = model(sino_gaps)
            sl_loss_g = loss_fn(out_g[0], img_sl).item()
            logger.info(f"Shepp-Logan loss with gaps = {sl_loss_g:.6f}")
            show_lpd_reconstruction(img_sl, sino_gaps[0, 0], out_g, sino_plane,
                                    f"{output_path}/recon_gaps_epoch_{epoch + 1:03d}.png",
                                    f"{exp.name} | epoch {epoch + 1}/{args.epochs} | gaps | SL loss {sl_loss_g:.4e}")
        return sl_loss

    ckpt_path = f"{output_path}/resume.pt"
    history = {k: [] for k in ("train_loss", "val_loss", "val_psnr", "val_ssim", "sl_loss")}
    best_val, start_epoch = float("inf"), 0

    if args.resume and os.path.exists(ckpt_path):
        ck = torch.load(ckpt_path, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"])
        optimizer.load_state_dict(ck["optimizer"])
        lr_scheduler.load_state_dict(ck["scheduler"])
        scaler.load_state_dict(ck["scaler"])
        history, best_val, file_name = ck["history"], ck["best_val"], ck["file_name"]
        start_epoch = ck["epoch"] + 1
        logger.info(f"Resumed from epoch {start_epoch}")


    for epoch in tqdm(range(start_epoch, args.epochs)):
        train_loader.dataset.set_epoch(epoch)
        torch.cuda.reset_peak_memory_stats()

        model.train()
        running_loss = 0.0
        bad_batches, n_good = 0, 0

        optimizer.zero_grad(set_to_none=True)
        n_micro = len(train_loader)
        for k, (sino_noisy, _, img_clean) in enumerate(train_loader):
            sino_noisy = sino_noisy.to(device).float().unsqueeze(1)          # (b, 1, R, V, P)
            sino_noisy = add_gaps(sino_noisy, args.gap_prob)                 # gaps added for fine-tuning
            img_clean = img_clean.to(device).float()                         # (b, W, D, H)

            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                output_img = model(sino_noisy)
            loss_value = loss_fn(output_img.float(), img_clean)

            # sparsity penalty on the learned edge weights (trained on, not logged in running_loss)
            pen = edge_penalty(model)
            loss_train = loss_value if pen is None else loss_value + exp.edge_l1 * pen

            if torch.isfinite(loss_value):
                # gradients add up over the micro-batches; / ACCUM_STEPS -> mean over the full batch
                scaler.scale(loss_train / ACCUM_STEPS).backward()
                running_loss += loss_value.item()
                n_good += 1
            else:
                bad_batches += 1
            del output_img, loss_value, loss_train

            # one optimizer step per ACCUM_STEPS micro-batches (and at the end of the epoch)
            if (k + 1) % ACCUM_STEPS == 0 or k + 1 == n_micro:
                scaler.unscale_(optimizer)                                   # before clipping
                grad_norm = clip_grad_norm_(model.parameters(), MAX_GRAD_NORM)
                scale = scaler.get_scale()
                scaler.step(optimizer)
                scaler.update()
                if not scale > scaler.get_scale():
                    lr_scheduler.step()
                if not torch.isfinite(grad_norm):
                    bad_batches += 1
                optimizer.zero_grad(set_to_none=True)

        running_loss /= max(n_good, 1)  # divide by n_good to ignore bad batches
        if bad_batches:
            logger.warning(f"Epoch {epoch + 1}: {bad_batches} non-finite batches skipped (loss scale {scaler.get_scale():.0f})")

        val_loss, val_psnr, val_ssim = evaluate()
        if not np.isfinite(val_loss):
            logger.error(f"Epoch {epoch + 1}: validation loss is {val_loss}; stopping. "
                         f"resume.pt still holds epoch {epoch} (last finite).")
            break
        history["train_loss"].append(running_loss)
        history["val_loss"].append(val_loss)
        history["val_psnr"].append(val_psnr)
        history["val_ssim"].append(val_ssim)

        peak = torch.cuda.max_memory_allocated() / 1e9
        reserved = torch.cuda.max_memory_reserved() / 1e9
        logger.info(f"Epoch {epoch + 1}/{args.epochs} - train {running_loss:.3e} | val {val_loss:.3e} | "
                            f"PSNR {val_psnr:.2f} | SSIM {val_ssim:.3f} {get_vram()} | peak {peak:.2f} GB (reserved {reserved:.2f} GB)")

        if val_loss < best_val:
            best_val = val_loss
            torch.save(model.state_dict(), f"{output_path}/{file_name}_best_val_weights.pt")

        if epoch % 5 == 0 or epoch == args.epochs - 1:
            history["sl_loss"].append((epoch, shepp_logan(epoch)))
            tables = edge_tables(model)
            if tables:
                history.setdefault("edge_weights", []).append((epoch, tables))
                logger.info(f"Learned edge weights at epoch {epoch + 1}:\n{format_edges(tables)}")

        tmp = ckpt_path + ".tmp"
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "scheduler": lr_scheduler.state_dict(), "scaler": scaler.state_dict(),
                    "history": history, "best_val": best_val, "epoch": epoch,
                    "file_name": file_name}, tmp)
        os.replace(tmp, ckpt_path)        # atomic: a kill mid-save never corrupts the checkpoint

    if np.isfinite(history["val_loss"][-1]):
        torch.save(model.state_dict(), f"{output_path}/{file_name}_final_weights.pt")
    tables = edge_tables(model)
    with open(f"{output_path}/{file_name}_metrics.pkl", "wb") as f:
        pickle.dump({"experiment": exp.__dict__, "history": history, "best_val_loss": best_val,
                     "edge_weights": tables,
                     "edge_init": [d.net.edge_weights.init_weight for d in model.dual_layers
                                   if isinstance(getattr(d, "net", None), GLMNetwork)
                                   and d.net.edge_weights is not None]}, f)
    if tables:
        with open(f"{output_path}/{file_name}_edge_weights.txt", "w") as f:
            f.write(format_edges(tables) + "\n")
        logger.info(f"Final learned edge weights:\n{format_edges(tables)}")
    logger.info(f"Done. Best val loss {best_val:.3e}")

    # clear memory
    del model, history
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def smoke(exp: Experiment, scan, norm_value, device, data_device, args) -> bool:
    """One training step per experiment (forward, backward, optimizer step), set up
    exactly like train(): AMP on CUDA and AdamW, so the peak memory shown is what
    training will really need."""
    seed_everything(args.seed, device)
    model = opt = out = loss = None
    try:
        model = build_model(exp, scan, norm_value, device)
        model.train()

        # one batch of data
        n = args.smoke_batch
        ds = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=n, seed=args.seed)
        sino, _, img = next(iter(DataLoader(ds, batch_size=n)))
        sino = sino.to(device).float().unsqueeze(1)          # (B, 1, R, V, P)
        img = img.to(device).float()                         # (B, W, D, H)

        # same settings as train()
        use_amp = device.type == "cuda"
        opt = torch.optim.AdamW(model.parameters(), lr=LEARNING_RATE)
        if use_amp:
            torch.cuda.reset_peak_memory_stats()

        # training step(s); with --smoke_steps > 1 the first step (warm-up, graph setup) is
        # reported separately and the rest are averaged
        times = []
        for _ in range(max(1, args.smoke_steps)):
            t0 = time.time()
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                out = model(sino)
                loss = nn.functional.mse_loss(out.float(), img)
            pen = edge_penalty(model)                        # learned graphs: same loss as train()
            (loss if pen is None else loss + exp.edge_l1 * pen).backward()
            opt.step()                                       # creates the Adam moments, as in training
            if device.type == "cuda":
                torch.cuda.synchronize()
            times.append(time.time() - t0)
        elapsed = times[0]

        assert out.shape == img.shape, f"output {tuple(out.shape)} vs image {tuple(img.shape)}"
        peak = f" | peak {torch.cuda.max_memory_allocated() / 1e9:.2f} GB" if use_amp else ""
        steady = ""
        if len(times) > 1:
            mean = sum(times[1:]) / (len(times) - 1)
            steady = (f", then {mean:.2f}s/step over {len(times) - 1} steps "
                      f"(~{mean * N_IMGS / n / 60:.1f} min per epoch of {N_IMGS} images, training steps only)")
        logger.info(f"SMOKE OK   {exp.name}: loss {loss.item():.3e}, {elapsed:.1f}s first step{steady} "
                    f"(batch {n}){peak}")
        return True

    except Exception:
        logger.error(f"SMOKE FAIL {exp.name}:\n{traceback.format_exc()}")
        return False

    finally:
        # free everything before the next experiment
        del model, opt, out, loss
        gc.collect()
        if device.type == "cuda":
            torch.cuda.empty_cache()
        elif device.type == "mps":
            torch.mps.empty_cache()


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--family", default="all", choices=["all", *EXPERIMENTS])
    parser.add_argument("--only", nargs="+", default=None, choices=list(ALL_EXPERIMENTS),
                    help="run these experiments by name (overrides --family)")
    parser.add_argument("--graph_norm", type=int, default=0,
                        help="GroupNorm groups in the GLM modules of graph duals (0 = off, e.g. 8 = on)")
    parser.add_argument("--scan", default='SmallPET', choices=list(SCANNERS))
    parser.add_argument("--slab_rings", type=int, default=8)
    parser.add_argument("--epochs", type=int, default=200)
    parser.add_argument("--data_seed", type=int, default=0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--smoke", action="store_true", help="one batch forward/backward per experiment, then exit")
    parser.add_argument("--smoke_batch", type=int, default=BATCH_SIZE)
    parser.add_argument("--smoke_steps", type=int, default=1,
                        help="training steps per smoke test; > 1 also reports the steady time per step")
    parser.add_argument("--diag_views", type=int, default=None,
                        help="override diagonal edges (views apart) of the learned-graph experiments")
    parser.add_argument("--force_cpu", action="store_true")
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--pretrained_dual0", default=None)
    parser.add_argument("--edge_lr_mult", type=float, default=EDGE_LR_MULT,
                        help="learning-rate multiplier of the learned edge weights")
    parser.add_argument("--edge_l1", type=float, default=0,
                        help="sparsity weight for learned-graph experiments (default: Experiment.edge_l1)")
    parser.add_argument("--freeze_edges", action="store_true",
                        help="learned graphs: keep the edge weights fixed (e.g. when fine-tuning with gaps)")
    parser.add_argument("--init_weights", default=None, help="start from these weights (fine-tuning)")
    parser.add_argument("--gap_mask", default=None, help="(R, V) bool mask, True = measured (data/gap_mask_minipet.pt)")
    parser.add_argument("--gap_prob", type=float, default=0.5, help="fraction of training samples with gaps")
    parser.add_argument("--suffix", default="", help="added to the run folder, e.g. _gaps")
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
            torch.mps.empty_cache()
        else:
            device = torch.device("cpu")
    # If an error occurs, default to CPU
    except Exception as e:
        device = torch.device("cpu")
        print(f"Error initializing device: {e}. Defaulting to CPU.")

    data_device = torch.device("cpu") if device.type == "mps" else device # scanner, projector, dataset
    print(f"Using {device} (projector / data on {data_device})")

    scan = get_scan(args.scan, data_device, args.slab_rings)

    norm_value = float(scan.proj.norm(xp, str(data_device))) ** 2

    if args.only:
        experiments = [ALL_EXPERIMENTS[name] for name in args.only]
    elif args.family == "all":
        experiments = list(ALL_EXPERIMENTS.values())
    else:
        experiments = EXPERIMENTS[args.family]
    if args.edge_l1 is not None:   # lambda sweep: override the penalty of the learned-graph experiments
        experiments = [replace(e, edge_l1=args.edge_l1) if e.learn_graph is not None else e
                       for e in experiments]
    if args.diag_views is not None:   # e.g. cost tests: --diag_views 1 / 2 / 3
        experiments = [replace(e, diag_views=args.diag_views) if e.learn_graph is not None else e
                       for e in experiments]

    if args.smoke:
        logger.remove(); logger.add(sys.stderr, level="INFO")
        results = {e.name: smoke(e, scan, norm_value, device, data_device, args) for e in experiments}
        print("\nSmoke test:", ", ".join(f"{k}={'OK' if v else 'FAIL'}" for k, v in results.items()))
        sys.exit(0 if all(results.values()) else 1)

    # Create the datasets
    train_pool = load_or_make_pool(f"data/pool_{scan.tag()}_box{PHANTOM_BOX_MM:g}mm_train_s{args.data_seed}.pt",
                               POOL_SIZE, tuple(scan.proj.in_shape), seed=args.data_seed,
                               voxel_size=scan.VOXEL_SIZE, box_mm=PHANTOM_BOX_MM)
    val_pool = load_or_make_pool(f"data/pool_{scan.tag()}_box{PHANTOM_BOX_MM:g}mm_val_s{args.data_seed}.pt",
                                 N_IMGS_VAL, tuple(scan.proj.in_shape), seed=args.data_seed + 1000,
                                 voxel_size=scan.VOXEL_SIZE, box_mm=PHANTOM_BOX_MM)

    train_set = PooledEllipsoids(train_pool, scan.proj, data_device, N_IMGS, noise_interval=NOISE_INTERVAL,
                                 blur_sigma_mm=BLUR_SIGMA_MM, seed=args.seed)
    val_set = PooledEllipsoids(val_pool, scan.proj, data_device, N_IMGS_VAL, noise_interval=NOISE_INTERVAL,
                               blur_sigma_mm=BLUR_SIGMA_MM, seed=args.seed + 1000, fixed=True)

    train_loader = DataLoader(train_set, batch_size=BATCH_SIZE // ACCUM_STEPS, shuffle=False)
    val_loader = DataLoader(val_set, batch_size=BATCH_SIZE, shuffle=False)

    for exp in experiments:
        try:
            train(exp, scan, norm_value, device, data_device, train_loader, val_loader, args)
        except Exception:
            logger.error(f"Experiment {exp.name} failed:\n{traceback.format_exc()}")