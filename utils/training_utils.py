
import os
import random
import sys
import time

import numpy as np
import odl
import torch
from einops import rearrange
import torch.nn.functional as F
from torchmetrics.functional.image import (peak_signal_noise_ratio,
                                           structural_similarity_index_measure)
from loguru import logger
 
sys.path.append(os.getcwd())
 
from utils.scanners import Scanner

def init_logger(output_path: str):
        # Set up logger
    logger.remove() # remove any existing logger
    log_format = "{time:YYYY-MM-DD HH:mm:ss} | {level} | {message}"

    # Add the logger to the console and the file
    logger.add(
        sink=sys.stderr,
        level="DEBUG",
        format=log_format,
        colorize=True,
        backtrace=True,
        diagnose=True,
    )
    # Log the initialisation
    logger.info("Initialised logger.")
    file_name = time.strftime("%Y%m%d_%H%M")

    log_file = f"{output_path}/{file_name}_logs.log"

    logger.add(
        sink=log_file,
        level="DEBUG",
        format=log_format,
        colorize=False,
        backtrace=True,
        diagnose=True,
    )
    # Log the log file path
    logger.info(f"Saving logs to {log_file}...")

    return file_name

class EarlyStopper:
    """Class to implement early stopping based on the loss."""

    def __init__(self, patience: int = 10, min_delta: float = 0.0):
        """Initialise the EarlyStopper.

        Args:
            patience (int, optional): The number of epochs to wait before stopping. Defaults to 10.
            min_delta (float, optional): The minimum change in loss to consider. Defaults to 0.0.
        """
        self.patience = patience
        self.min_delta = min_delta
        self.counter = 0
        self.min_loss = float("inf")

    def early_stop(self, loss: float, model: torch.nn.Module, path: str) -> bool:
        """Check if the training should be stopped based on the loss.

        Args:
            loss (float): The loss value to check.
            model (torch.nn.Module): The model to save if the training should be stopped.
            path (str): The path to save the model.

        Returns:
            bool: Whether the training should be stopped.
        """
        # If the loss is less than the minimum loss, save the model
        if loss < self.min_loss:
            self.min_loss = loss
            self.counter = 0
            # Save the model
            torch.save(model.state_dict(), path)

        # If difference between the loss and the minimum loss is less than the minimum delta, increment the counter
        elif loss > (self.min_loss + self.min_delta):
            self.counter += 1
            if self.counter >= self.patience:
                return True  # Stop the training
        return False
    
def get_shepp_logan_sino(scan: Scanner, device, data_device = None, noise_level: float = 0.5, generator = None, box_mm=80.0, sigma_mm=2.0):
    img = make_shepp_logan_mm(scan, box_mm).to(data_device)
    
    # Apply Gaussian blur to the image
    img_blur = blur_mm(img, scan.VOXEL_SIZE, sigma_mm)

    # Foward project the Shepp-Logan phantom to obtain the sinogram
    sino = scan.proj(img_blur)
 
    # Clamp the sinogram to be non-negative
    x_noisy = torch.clamp_min(sino, 0)
    # Add Poisson noise, noise_level 0,.5
    x_noisy = torch.poisson(x_noisy / noise_level, generator=generator) * noise_level
 
    # FIX: model weights are float32, the phantom is float64
    return sino.float().to(device), x_noisy.float().to(device), img_blur.float().to(device)

def get_vram() -> str:
    """Get the available VRAM.

    Returns:
        str: The used VRAM / the total VRAM
    """
    # string = "| VRAM: N/A"
    # if torch.cuda.is_available():
    #     free = torch.cuda.mem_get_info()[0] / 1024**3
    #     total = torch.cuda.mem_get_info()[1] / 1024**3
    #     string = f"| VRAM: {total - free:.2f}/{total:.2f}GB"

    if torch.cuda.is_available():
        return f"| VRAM{torch.cuda.memory_allocated() / 1e9:.2f} GB"
    if torch.backends.mps.is_available():
        return f"| VRAM: {torch.mps.current_allocated_memory() / 1e9:.2f} GB"
    return "| VRAM: N/A"

def seed_everything(seed: int, device: torch.device):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    elif device.type == "mps":
        torch.mps.manual_seed(seed)

def central_slice_metrics(pred: torch.Tensor, target: torch.Tensor) -> tuple:
    """PSNR / SSIM on the central axial slice. pred, target: (B, W, D, H), images in [0, 1]."""
    d = pred.shape[2] // 2
    p, t = pred[:, :, d, :].unsqueeze(1).float(), target[:, :, d, :].unsqueeze(1).float()
    return (peak_signal_noise_ratio(p, t, data_range=1.0).item(),
            structural_similarity_index_measure(p, t, data_range=1.0).item())
 
 
def central_direct_plane(scan: Scanner) -> int:
    ld = scan.lor_desc
    direct = (torch.as_tensor(ld.start_plane_index) == torch.as_tensor(ld.end_plane_index)).nonzero().flatten()
    return int(direct[len(direct) // 2])

def gaussian_blur_3d(img, kernel_size=5, sigma=2.0):
    """Separable Gaussian blur of a (W, D, H) volume along all three axes.
    kernel_size / sigma: one value or one per axis (in voxels)."""
    sigmas = (float(sigma),) * 3 if np.isscalar(sigma) else tuple(float(s) for s in sigma)
    ksizes = (int(kernel_size),) * 3 if np.isscalar(kernel_size) else tuple(int(k) for k in kernel_size)
    x = img[None, None]                                           # (1, 1, W, D, H)
    for axis, (s, ks) in enumerate(zip(sigmas, ksizes)):
        if s <= 0 or ks <= 1:
            continue
        k = ks // 2
        t = torch.arange(-k, k + 1, dtype=img.dtype, device=img.device)
        g = torch.exp(-t ** 2 / (2 * s ** 2))
        g = g / g.sum()
        shape = [1] * 5
        shape[2 + axis] = 2 * k + 1
        pad = [0] * 6                                             # F.pad order: H, D, W (last dim first)
        pad[2 * (2 - axis)] = pad[2 * (2 - axis) + 1] = k
        mode = "reflect" if k < img.shape[axis] else "replicate"  # reflect needs pad < size
        x = F.conv3d(F.pad(x, pad, mode=mode), g.view(shape))
    return x[0, 0]


def blur_mm(img, voxel_size, sigma_mm):
    """Isotropic Gaussian blur with sigma in mm, converted per axis with voxel_size (W, D, H) in mm.
    Kernel truncated at 3 sigma."""
    sig = [sigma_mm / float(v) for v in voxel_size]
    ks = [2 * int(np.ceil(3 * s)) + 1 for s in sig]
    return gaussian_blur_3d(img, ks, sig)


def phantom_space(voxel_size, img_shape, box_mm=80.0):
    """Cube of side box_mm (at least the scanner FOV) on the scanner's voxel grid, axes (W, D, H).
    Ellipsoid parameters normalised to this cube mean the same mm on every scanner."""
    vox = [float(v) for v in voxel_size]
    L = max([box_mm] + [n * v for n, v in zip(img_shape, vox)])
    shape = [max(int(round(L / v)), int(n)) for v, n in zip(vox, img_shape)]
    return odl.uniform_discr([-L / 2] * 3, [L / 2] * 3, shape, dtype="float32")


def make_shepp_logan_mm(scan, box_mm=80.0):
    """Modified 3D Shepp-Logan in a box_mm cube, sampled on the scanner grid and centre-cropped
    to the image (W, D, H). Same orientation as before; assumes square in-plane (W == H)."""
    vox = [float(v) for v in scan.VOXEL_SIZE]                     # (W, D, H)
    W, D, H = scan.IMG_SHAPE
    L = max([box_mm] + [n * v for n, v in zip((W, D, H), vox)])
    n = [max(int(round(L / v)), m) for v, m in zip(vox, (W, D, H))]
    space = odl.uniform_discr([-L / 2] * 3, [L / 2] * 3, (n[0], n[2], n[1]), dtype="float32")  # odl z = axial
    sl = torch.tensor(odl.phantom.shepp_logan(space, modified=True).asarray(), dtype=torch.float32).flip(1)
    vol = rearrange(sl, "w h d -> h d w")
    s = [(a - b) // 2 for a, b in zip(vol.shape, (W, D, H))]
    return torch.clamp(vol[s[0]:s[0] + W, s[1]:s[1] + D, s[2]:s[2] + H], 0, 1)