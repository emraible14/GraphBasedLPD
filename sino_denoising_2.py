import array_api_compat.numpy as xp
import torch
import torch.nn as nn
import odl
from einops import rearrange
from torchvision.transforms import functional as F
import sys
import os
from utils.dataset import RandomEllipsoids
import time
import argparse
from tqdm import tqdm
 
 
from loguru import logger
 
sys.path.append(os.getcwd())
 
import matplotlib.pyplot as plt
from utils.scanners import Scanner, MiniPETScanner
from utils.plots import plot_img, plot_sino
from utils.sino_graph import build_graph, check_wrap, MODES
from models.glm2 import GLMNetwork
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
 
 
def get_shepp_logan_sino(scan: Scanner, device):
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
 
    # FIX: model weights are float32, the phantom is float64
    return sino.float(), x_noisy.float(), img_blur.float()
 
 
@torch.no_grad()  # FIX: evaluation must not build an autograd graph
def denoise_single(model, sino, graph):
    """Denoise one (R, V, P) sinogram -> (R, V, P)."""
    was_training = model.training
    model.eval()
    out = model(sino[None, None], **graph.as_kwargs())[0, 0]   # FIX: (1, 1, R, V, P) in, [0, 0] out
    model.train(was_training)
    return out
 
def show_denoiser(img, x, x_noisy, x_pred, num_epochs, output_path, n_imgs, sl_loss, running_loss, epoch_number, graph, show=False):
    img = img.detach().float().cpu().numpy()
    x = x.detach().float().cpu().numpy()
    x_noisy = x_noisy.detach().float().cpu().numpy()
    x_pred = x_pred.detach().float().cpu().numpy()
 
    plt.figure(figsize=(15, 4))
    plt.suptitle(f'Model running loss: {running_loss:.6f}')
 
    img_slice = min(20, img.shape[1] - 1)
    sino_slice = x.shape[2] // 2
 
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
 
def show_image_slices(img):
    img = img.cpu().numpy()
    print('image shape: ', img.shape)
 
    h, d, w = img.shape
 
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
 
    axes[0].imshow(img[h // 2, :, :], cmap="gray")
    axes[0].set_title("Sagittal")
 
    axes[1].imshow(img[:, d // 2, :], cmap="gray")
    axes[1].set_title("Coronal")
 
    axes[2].imshow(img[:, :, w // 2], cmap="gray")
    axes[2].set_title("Axial")
 
    for ax in axes:
        ax.axis("off")
 
    plt.tight_layout()
    plt.show()
 
def get_vram() -> str:
    """Get the available VRAM.

    Returns:
        str: The used VRAM / the total VRAM
    """
    string = "| VRAM: N/A"
    if torch.cuda.is_available():
        free = torch.cuda.mem_get_info()[0] / 1024**3
        total = torch.cuda.mem_get_info()[1] / 1024**3
        string = f"| VRAM: {total - free:.2f}/{total:.2f}GB"
    return string


def train(device, num_epochs, n_imgs, graph_mode):
    WEIGHT_DECAY: float = 1.0e-2
    LEARNING_RATE: float = 1.0e-4
 
    output_path = f"outputs/GLM_2/{graph_mode}"   # one folder per graph
    if not os.path.exists(output_path):
        os.makedirs(output_path)
 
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
    logger.info(f"Model - GLM 2 - Graph - {graph_mode} - Epochs - {str(num_epochs)} - Images - {str(n_imgs)}")
 
    scan = MiniPETScanner(device)
 
    # FIX: one graph (incl. edge_flip) used for training and all evaluations
    graph = build_graph(scan, graph_mode)
    logger.info(graph.summary())
    logger.info(f"Wrap check (flip should be ~adjacent_views, << no_flip): {check_wrap(scan)}")
 
    # dataset
    # Create the synthetic dataset
    synthetic_dataset = RandomEllipsoids(
        device,
        projector=scan.proj,
        n_imgs=n_imgs,
    )
    # TODO: consider adjusting batch size and number of workers?
    data_loader = DataLoader(synthetic_dataset, batch_size=6, shuffle=False)
 
    # training
    model = GLMNetwork(c_hidden=16,
                       kernel_size=7,
                       num_modules=3).to(device)
 
    logger.info(
        f"Model number of parameters: {sum(p.numel() for p in model.parameters()):,}"
    )
 
    # FIX: the old condition only ever tested "'weight' in name"
    no_decay_keys = ('batchnorm', 'layernorm', 'relative_bias_table', 'pixel_position')
    no_decay = []
    decay = []
    for name, param in model.named_parameters():
        if 'weight' in name and not any(k in name for k in no_decay_keys):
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
 
    # FIX: float16 autocast + GradScaler only on CUDA; plain float32 on CPU
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", growth_interval=10, enabled=use_amp)
 
    x_sl, x_noisy_sl, img_sl = get_shepp_logan_sino(scan, device)
 
    def eval_shepp_logan(epoch_number):
        x_pred_sl = denoise_single(model, x_noisy_sl, graph)
        sl_loss = loss_fn(x_pred_sl, x_sl).item()
        logger.info(f"Shepp-Logan Loss: {sl_loss:.6f}")
        show_denoiser(img_sl,
                      x_sl,
                      x_noisy_sl,
                      x_pred_sl,
                      num_epochs, output_path, n_imgs, sl_loss=sl_loss, running_loss=running_loss, epoch_number=epoch_number)
 
    for epoch in tqdm(range(num_epochs)):
        model.train()
        running_loss = 0.0
 
        for batch, data in enumerate(data_loader):
            sino_noisy, sino_clean, img = data      # each sino is (B, R, V, P)
            sino_noisy = sino_noisy.float().unsqueeze(1)    # -> (B, C, R, V, P)
            sino_clean = sino_clean.float()
 
            # Zero the parameter gradients
            optimizer.zero_grad(set_to_none=True)
 
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                # Forward pass
                x_pred = model(sino_noisy, **graph.as_kwargs())
                loss = loss_fn(x_pred.squeeze(1), sino_clean)
 
            # Backward pass
            scaler.scale(loss).backward()
 
            # FIX: unscale before clipping, so max_norm applies to the true gradients
            scaler.unscale_(optimizer)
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
 
        running_loss /= len(data_loader)
        logger.info(f"Epoch {epoch}, Loss: {running_loss:.6f}")
 
        if epoch % 5 == 0:
            eval_shepp_logan(epoch)
 
    # also compute at the end
    eval_shepp_logan(epoch)
 
    torch.save(model.state_dict(), f"{output_path}/epochs_{str(num_epochs)}_nimgs_{str(n_imgs)}_weights.pt")
 
if __name__ == "__main__":
    try:
        # Check which device is available and set it accordingly
        if torch.cuda.is_available():
            device = torch.device("cuda")
            num_gpus = torch.cuda.device_count()
            print(f"Using CUDA with {num_gpus} GPU(s)...")
            # Empty the cache to avoid memory issues
            torch.cuda.empty_cache()
        else:
            device = torch.device("cpu")
            print("Using CPU...")
    # If an error occurs, default to CPU
    except Exception as e:
        device = torch.device("cpu")
        print(f"Error initializing device: {e}. Defaulting to CPU.")
 
    num_epochs = 5
    n_imgs = 5
 
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph_mode', type=str, default='all', choices=['all', *MODES],
                        help="which graph to train on; 'all' trains one model per graph")
    args = parser.parse_args()
 
    modes = MODES if args.graph_mode == 'all' else (args.graph_mode,)
    for mode in modes:
        train(device, num_epochs=num_epochs, n_imgs=n_imgs, graph_mode=mode)