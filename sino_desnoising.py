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
from utils.graph_builder import GraphBuilder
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

        plt.savefig(f'{output_path}/epochs_{str(epoch_number+1)}_{str(num_epochs)}_nimgs_{str(n_imgs)}_multipool_{pool}_perpixel', dpi=300)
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

def train(device, num_epochs, n_imgs, pool, include_global, model_type):
    WEIGHT_DECAY: float = 1.0e-2
    LEARNING_RATE: float = 1.0e-4

    output_path = f"outputs/GLM_{model_type}"
    if include_global:
        output_path = output_path + "_global"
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
    logger.info(f"Model - GLM {model_type} global_{include_global} - Epochs - {str(num_epochs)} - Images - {str(n_imgs)} - Pooling - {pool}")

    logger.info("here")
    logger.info(f"cud available {torch.cuda.is_available()}")
    scan = MiniPETScanner(device)

    graph_builder = GraphBuilder(scan)
    logger.info(f'local edges: {graph_builder.local_edge_index.shape}')  # (2, num_edges)
    logger.info(f'global edges: {graph_builder.global_edge_index.shape}')  # (2, num_edges)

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
    R = scan.lor_desc.num_rad
    model = GLMNetwork(R=R, 
                       c_hidden=16, 
                       kernel_size=7,
                       num_modules=3, 
                       pool=pool, 
                       k=8, 
                       include_global=include_global, 
                       model_type=model_type).to(device)
    
    logger.info(
        f"Model number of parameters: {sum(p.numel() for p in model.parameters()):,}"
    )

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

    scaler = torch.cuda.amp.GradScaler(growth_interval=10)

    x_sl, x_noisy_sl, img_sl = get_shepp_logan_sino(scan)

    for epoch in tqdm(range(num_epochs)):
        model.train()
        running_loss = 0.0

        for batch, data in enumerate(data_loader):
            sino_noisy, sino_clean, img = data      # each sino is (B, R, V, P)

            #show_image_slices(images.squeeze(0))
            with torch.autocast(device_type="cuda", dtype=torch.float16):
                for param in model.parameters():
                    param.grad = None

                x_pred = model(sino_noisy, 
                               graph_builder.local_edge_index, 
                               graph_builder.global_edge_index,
                               graph_builder.local_edge_weight,
                               graph_builder.global_edge_weight)
                loss = loss_fn(x_pred, sino_clean)

            # # Forward
            # x_pred = model(x_noisy, graph_builder.edge_index, graph_builder.edge_weight)
            # # TODO
            # # Loss (denoise)
            # loss = loss_fn(x_pred, x_clean)

            # optimizer.zero_grad()
            # loss.backward()
            # optimizer.step()

            scaler.scale(loss).backward()
            scaler.step(optimizer)
            scale = scaler.get_scale()
            scaler.update()

            skip_lr_sched = (scale > scaler.get_scale())
            if not skip_lr_sched:
                lr_scheduler.step()

            running_loss += loss.item()
        
        running_loss /= len(data_loader)
        logger.info(f"Epoch {epoch}, Loss: {running_loss:.6f}")

        if epoch % 5 == 0:
            x_pred_sl = model(x_noisy_sl,
                  graph_builder.local_edge_index, graph_builder.global_edge_index,
                  graph_builder.local_edge_weight, graph_builder.global_edge_weight)
            loss = loss_fn(x_pred_sl, x_sl)
            logger.info(f"Shepp-Logan Loss: {loss:.6f}")
            show_denoiser(img_sl, 
                          x_sl, 
                          x_noisy_sl, 
                          x_pred_sl, 
                          num_epochs, pool, output_path, n_imgs, sl_loss=loss, running_loss=running_loss, epoch_number=epoch)

    # also compute at the end
    x_pred_sl = model(x_noisy_sl, graph_builder.local_edge_index, graph_builder.global_edge_index)
    loss = loss_fn(x_pred_sl, x_sl)
    logger.info(f"Shepp-Logan Loss: {loss:.6f}")
    show_denoiser(img_sl, 
                    x_sl, 
                    x_noisy_sl, 
                    x_pred_sl, 
                    num_epochs, pool, output_path, n_imgs, sl_loss=loss, running_loss=running_loss, epoch_number=epoch)

    torch.save(model.state_dict(), f"{output_path}/epochs_{str(num_epochs)}_nimgs_{str(n_imgs)}_multipool_{pool}_weights.pt")

if __name__ == "__main__":
    # # choose a device (CPU or CUDA GPU)
    # if "numpy" in xp.__name__:
    #     # using numpy, device must be cpu
    #     device = "cpu"
    # elif "cupy" in xp.__name__:
    #     # using cupy, only cuda devices are possible
    #     device = xp.cuda.Device(0)
    # elif "torch" in xp.__name__:
    #     # using torch valid choices are 'cpu' or 'cuda'
    #     device = "cuda"
    # Initialize device, could move to helper function later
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
    n_imgs = 1000

    parser = argparse.ArgumentParser()
    parser.add_argument('--pool', type=bool, default=False)
    parser.add_argument('--include_global', type=bool, default=False)
    parser.add_argument('--model_type', type=str, default=None)
    args = parser.parse_args()

    train(device, num_epochs=num_epochs, n_imgs=n_imgs, pool=args.pool, include_global=args.include_global, model_type=args.model_type)