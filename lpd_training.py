import array_api_compat.numpy as xp
import torch
import torch.nn as nn
import odl
from einops import rearrange
from torchvision.transforms import functional as F
import sys
import os
import numpy as np
from utils.dataset import RandomEllipsoids
import time
import argparse
from tqdm import tqdm

from loguru import logger

from models.lpd import LPD
from models.unet import UNet3D
from utils.scanners import MiniPETScanner

from torch.optim.adamw import AdamW
from torch.optim.lr_scheduler import OneCycleLR
from torch.cuda.amp import GradScaler
from torch.nn.utils import clip_grad_norm_
from utils.dataset import RandomEllipsoids
from torch.utils.data import DataLoader
from torchmetrics.image import PeakSignalNoiseRatio, StructuralSimilarityIndexMeasure
import time
import pickle


sys.path.append(os.getcwd())

import matplotlib.pyplot as plt
from utils.scanners import Scanner, MiniPETScanner
from utils.plots import plot_img, plot_sino
from utils.graph_builder import GraphBuilder
from models.simple_gnn import SimpleGNN
from models.glm import GLMNetwork
from torch.utils.data import DataLoader

def get_shepp_logan_sino(scan: Scanner):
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
        dtype="float64",
    )

    # Create a 3D Shepp-Logan phantom and convert it to a PyTorch tensor
    sl_phantom: odl.DiscretizedSpaceElement = odl.phantom.shepp_logan(
        space=uniform_space, modified=True
    )

    # Get the central slices of the Shepp-Logan phantom
    slice_start = scan.IMG_DEPTH - scan.IMG_DEPTH // 2 - 1
    slice_end = scan.IMG_DEPTH + scan.IMG_DEPTH // 2
    img: torch.Tensor = rearrange(
        torch.tensor(sl_phantom, dtype=torch.float64).to(device).flip(1),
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
    sino: torch.Tensor = scan.proj(img_blur)

    # Clamp the sinogram to be non-negative
    x_noisy = torch.clamp_min(sino, 0)
    # Add Poisson noise, noise_level 0,.5
    x_noisy = torch.poisson(x_noisy / 0.5) * 0.5

    return sino, x_noisy, img_blur

def show_denoiser(img, x, x_noisy, x_pred, num_epochs, pool, output_path, n_imgs, sl_loss, running_loss, epoch_number, show=False):
    x_pred = x_pred.detach()

    plt.figure(figsize=(15, 4))
    plt.suptitle(f'Model running loss: {running_loss:.6f}')

    img_slice = 20
    sino_slice = 40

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

        plt.savefig(f'{output_path}/epochs_{str(epoch_number+1)}_{str(num_epochs)}_nimgs_{str(n_imgs)}_multipool_{pool}', dpi=300)
    plt.close()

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


def init_weights(m: torch.nn.Module) -> None:
    """Initialise the weights of the model using a normal distribution with mean 0 and standard deviation 0.01.

    Args:
        m (torch.nn.Module): The model to initialise the weights for.

    Returns:
        None: The weights of the model are initialised.
    """

    if isinstance(m, (nn.Linear, nn.Conv2d)):
        # Initialise weights to a normal distribution with mean 0 and standard deviation 0.01
        nn.init.normal_(m.weight, mean=0.0, std=0.01)

        # Initialise bias to a small constant value (0.01)
        if m.bias is not None:
            m.bias.data.fill_(0.01)

def init_model(model_type: str, n_iter: int, scan: Scanner):
    # Primal layers will always be Unet3D
    primal_layers = nn.ModuleList(
        [
            UNet3D(
                in_channels=i + 1,
                out_channels=1,
                num_layers=3,
                features_start=32,
                kernel_size=3,
                activation=nn.ReLU,
                normalisation=nn.BatchNorm3d,
                dual=False,
            )
            for i in range(n_iter)
        ]
    )

    if model_type == 'Unet3D':
        dual_layers = nn.ModuleList(
            [
                UNet3D(
                    in_channels=(i + 1 if i == 0 else i + 2),
                    out_channels=1,
                    num_layers=3,
                    features_start=32,
                    kernel_size=3,
                    activation=nn.ReLU,
                    normalisation=nn.BatchNorm3d,
                    dual=True,
                )
                for i in range(n_iter)
            ]
        )
    elif model_type == 'GLM':
        dual_layers = nn.ModuleList(
            [
                GLMNetwork(
                    R=scan.lor_desc.num_rad, 
                    c_hidden=16, 
                    kernel_size=7,
                    num_modules=3, 
                    pool=False, 
                    include_global=False, 
                    model_type='gcn'
                )
                for i in range(n_iter)
            ]
        )

    # Calculate the normalisation value
    norm_value = (scan.proj.norm(xp, str(device))) ** 2

    # Initialise the full model
    model = LPD(
        n_iter=n_iter,
        projector=scan.proj,
        primal_layers=primal_layers,
        dual_layers=dual_layers,
        normalisation_value=norm_value,
        use_3d=True,
    )

    # Print the number of parameters
    logger.info(
        f"{model_type} - number of parameters: {sum(p.numel() for p in model.parameters()):,}"
    )

    # Initialise the weights of the model
    # TODO: not sure we need this
    model.apply(init_weights)

    return model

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

def train(device, num_epochs, n_imgs, model_type):
    # LPD parameters
    NUM_LPD_ITERATIONS: int = 3

    # Training parameters
    WEIGHT_DECAY: float = 1.0e-2
    LEARNING_RATE: float = 1.0e-4
    USE_EARLY_STOPPING: bool = True
    SAVE_OUTPUT: bool = True

    # Dataset parameters
    BATCH_SIZE: int = 6
    N_IMGS: int = n_imgs
    # Noise and blur parameters
    NOISE_INTERVAL: tuple = [0.1, 1.2]
    KERNEL_SIZE: int = 5
    SIGMA: float = 2.0

    output_path = f"outputs/LPD_{model_type}"
    if not os.path.exists(output_path):
        os.makedirs(output_path)

    init_logger(output_path)
    logger.info(f"Model - LPD {model_type} - Epochs - {str(num_epochs)} - Images - {str(n_imgs)}")

    scan = MiniPETScanner(device)

    # Create the synthetic dataset
    synthetic_dataset = RandomEllipsoids(
        device,
        projector=scan.proj,
        n_imgs=n_imgs,
        noise_interval=NOISE_INTERVAL,
        kernel_size=KERNEL_SIZE,
        sigma=SIGMA
    )
    # TODO: consider adjusting batch size and number of workers?
    data_loader = DataLoader(synthetic_dataset, batch_size=BATCH_SIZE, shuffle=False)

    graph_builder = GraphBuilder(scan)
    logger.info(f'local edges: {graph_builder.local_edge_index.shape}')  # (2, num_edges)
    logger.info(f'global edges: {graph_builder.global_edge_index.shape}')  # (2, num_edges)

    model = init_model(model_type=model_type, n_iter=NUM_LPD_ITERATIONS, scan=scan)

    no_decay = []
    decay = []
    for name, param in model.named_parameters():
        if 'weight' in name and 'batchnorm' and 'layernorm' and 'relative_bias_table' and 'pixel_position' not in name:
            decay.append(param)
        else:
            no_decay.append(param)

    optimizer = torch.optim.AdamW([
        {'params': decay, 'weight_decay': WEIGHT_DECAY},
        {'params': no_decay, 'weight_decay': 0}
    ], lr=LEARNING_RATE)
    lr_scheduler = torch.optim.lr_scheduler.OneCycleLR(optimizer, 
                          max_lr=5*LEARNING_RATE,  # taken from Simone's implementation 
                          steps_per_epoch=len(data_loader),
                          epochs=num_epochs)


    loss_fn = nn.MSELoss()

    # Create the early stopper
    early_stopper = EarlyStopper(patience=20)
    stopped: bool = False

    scaler = torch.amp.GradScaler(growth_interval=10)

    # Initialise torchmetrics
    psnr_metric = PeakSignalNoiseRatio(data_range=1.0).to(device) # TODO is this the right data_range?
    ssim_metric = StructuralSimilarityIndexMeasure(data_range=1.0).to(device)

    x_sl, x_noisy_sl, img_sl = get_shepp_logan_sino(scan)

    psnr_epoch = []
    ssim_epoch = []
    loss_epoch = []

    for epoch in tqdm(range(num_epochs)):
        running_loss = 0.0
        ssim_batch = []
        psnr_batch = []

        model.train()

        for batch, data in enumerate(data_loader):
            logger.info(f"{epoch + 1}/{num_epochs} - batch {batch + 1}/{len(data_loader)}")

            sino_noisy, sino_clean, img_clean = data

            #show_image_slices(images.squeeze(0))
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                # Zero the parameter gradients
                optimizer.zero_grad(set_to_none=True)

                # Forward pass
                output_img = model(sino_noisy)
                loss_value = loss_fn(output_img, img_clean)

            # Backward pass
            scaler.scale(loss_value).backward()

            # Gradient norm clipping - #TODO not done by Anton
            max_norm = 5.0
            clip_grad_norm_(model.parameters(), max_norm)

            scaler.step(optimizer)
            scale = scaler.get_scale()
            scaler.update()

            # Optionally update the learning rate
            skip_lr_sched = scale > scaler.get_scale()
            if not skip_lr_sched:
                lr_scheduler.step()

            running_loss += loss.item()
            # Calculate PSNR and SSIM
            psnr_batch.append(psnr_metric(output_img.detach(), img_clean.detach()))
            ssim_batch.append(ssim_metric(output_img.detach(), img_clean.detach()))
        
        running_loss /= len(data_loader)

        # Calculate the average PSNR and SSIM over the epoch
        psnr_value = torch.stack(psnr_batch).mean().item()
        ssim_value = torch.stack(ssim_batch).mean().item()

        logger.info(
            f"Epoch {epoch + 1}/{num_epochs} - loss {running_loss:.2e}; PSNR {psnr_value:.3f}; SSIM {ssim_value:.3f}"
        )

        # Append the metrics to the lists
        psnr_epoch.append(psnr_value)
        ssim_epoch.append(ssim_value)
        loss_epoch.append(running_loss)

        if epoch % 5 == 0:
            output_img_sl = model(x_noisy_sl)
            loss = loss_fn(output_img_sl, img_sl)
            logger.info(f"Shepp-Logan Loss: {loss:.6f}")
            show_denoiser(img_sl, 
                          x_sl, 
                          x_noisy_sl, 
                          output_img_sl, 
                          num_epochs, output_path, n_imgs, sl_loss=loss, running_loss=running_loss, epoch_number=epoch)
            
        if USE_EARLY_STOPPING and epoch > 100:
            if early_stopper.early_stop(running_loss, model, weights_path):
                print("Early stopping activated!")
                stopped = True
                break

    # also compute at the end
    output_img_sl = model(x_noisy_sl)
    loss = loss_fn(output_img_sl, img_sl)
    logger.info(f"Shepp-Logan Loss: {loss:.6f}")
    show_denoiser(img_sl, 
                    x_sl, 
                    x_noisy_sl, 
                    output_img_sl, 
                    num_epochs, output_path, n_imgs, sl_loss=loss, running_loss=running_loss, epoch_number=epoch)

    if SAVE_OUTPUT:
        if not USE_EARLY_STOPPING:
            # Save the weights of the model
            torch.save(model.state_dict(), weights_path)
        # Save metrics
        metrics = {
            "loss": loss_epoch,
            "psnr": psnr_epoch,
            "ssim": ssim_epoch,
        }
        with open(f"{output_path}/{file_name}_metrics.pkl", "wb") as f:
            pickle.dump(metrics, f)

if __name__ == "__main__":
    try:
        # Check which device is available and set it accordingly
        if torch.cuda.is_available():
            device = torch.device("cuda")
            num_gpus = torch.cuda.device_count()
            print(f"Using CUDA with {num_gpus} GPU(s)...")
            # Empty the cache to avoid memory issues
            torch.cuda.empty_cache()
    
        # elif torch.backends.mps.is_available(): # TODO look at this later
        #     device = torch.device("mps")
        #     print("Using MPS (Metal Performance Shaders)...")
        else:
            device = torch.device("cpu")
            print("Using CPU...")
    # If an error occurs, default to CPU
    except Exception as e:
        device = torch.device("cpu")
        print(f"Error initializing device: {e}. Defaulting to CPU.")

    num_epochs = 30
    n_imgs = 500

    parser = argparse.ArgumentParser()
    parser.add_argument('--model_type', type=str, default=None)
    args = parser.parse_args()

    train(device, num_epochs=num_epochs, n_imgs=n_imgs, pool=args.pool, include_global=args.include_global, model_type=args.model_type)