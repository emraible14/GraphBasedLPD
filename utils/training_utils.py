
import os
import random
import sys
import time

import numpy as np
import odl
import torch
from einops import rearrange
from torchvision.transforms import functional as F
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
    
def get_shepp_logan_sino(scan: Scanner, device, data_device = None, noise_level: float = 0.5, generator = None):
    # Create shepp-logan phantom
    # Create a 3D uniform space
    uniform_space: odl.DiscretizedSpace = odl.uniform_discr(
        min_pt=(0.0, -20.0, -20.0),
        max_pt=(0.5, 20.0, 20.0),
        shape=(
            scan.IMG_WIDTH,
            scan.IMG_HEIGHT,
            scan.IMG_DEPTH * 2,
        ),  # double the depth to have enough space for the central slices
        dtype="float32",
    )
 
    # Create a 3D Shepp-Logan phantom and convert it to a PyTorch tensor
    sl_phantom: odl.DiscretizedSpaceElement = odl.phantom.shepp_logan(
        space=uniform_space, modified=True
    )
 
    # Get the central slices of the Shepp-Logan phantom
    slice_start = scan.IMG_DEPTH - scan.IMG_DEPTH // 2 - 1
    slice_end = scan.IMG_DEPTH + scan.IMG_DEPTH // 2
    img: torch.Tensor = rearrange(
        torch.tensor(sl_phantom, dtype=torch.float32).flip(1),
        "w h d -> h d w",
    )[:, slice_start:slice_end, :]
 
    # Normalise the Shepp-Logan phantom
    img = torch.clamp(img, 0, 1)
 
    # Apply Gaussian blur to the image
    img_blur = F.gaussian_blur(
        img,
        kernel_size=5,
        sigma=2.0,
    )
 
    # Foward project the Shepp-Logan phantom to obtain the sinogram
    img_blur = torch.as_tensor(img_blur, dtype=torch.float32, device=data_device)
    sino: torch.Tensor = scan.proj(img_blur)
 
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