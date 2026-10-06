import torch
import torch.nn as nn
import sys
import os
from utils.dataset import RandomEllipsoids
import argparse
from tqdm import tqdm
import numpy as np, random

 
from loguru import logger
 
sys.path.append(os.getcwd())
 
import matplotlib.pyplot as plt
from utils.scanners import MiniPETScanner, SmallPETScanner
from utils.sino_graph_2 import build_graph, check_wrap, build_hierarchy, MODES, AXIAL
from utils.training_utils import EarlyStopper, init_logger, get_shepp_logan_sino, get_vram
from models.glm import GLMNetwork
from models.gunet import GUNet
from torch.utils.data import DataLoader
from torch.nn.utils import clip_grad_norm_
 
 
@torch.no_grad()  # FIX: evaluation must not build an autograd graph
def denoise_single(model, sino, hier):
    """Denoise one (R, V, P) sinogram -> (R, V, P)."""
    was_training = model.training
    model.eval()
    out = model(sino[None, None], hier)[0, 0]   # FIX: (1, 1, R, V, P) in, [0, 0] out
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


def train(device, num_epochs, n_imgs, graph_mode, axial: str = "shift", seed=0):
    np.random.seed(seed)
    random.seed(seed)
    torch.manual_seed(seed)
    data_device = torch.device("cpu") if device.type == "mps" else device # scanner, projector, dataset
    if device.type == "cuda":
        torch.cuda.manual_seed_all(seed)
    elif device.type == "mps":
        torch.mps.manual_seed(seed)


    # Training parameters
    WEIGHT_DECAY: float = 1.0e-2
    LEARNING_RATE: float = 1.0e-4
    USE_EARLY_STOPPING: bool = False

    # Dataset parameters
    BATCH_SIZE: int = 6
    N_IMGS: int = n_imgs
    # Noise and blur parameters
    NOISE_INTERVAL: tuple = [0.1, 1.2]
    KERNEL_SIZE: int = 5
    SIGMA: float = 2.0
 
    scan = SmallPETScanner(data_device)

    tag = f"{type(scan).__name__}_mrd{scan.MAX_RING_DIFFERENCE}"
    model_label = graph_mode if graph_mode == "local" else f"{graph_mode}_{axial}"
    output_path = f"outputs/GUNet/{tag}/{model_label}"

    if not os.path.exists(output_path):
        os.makedirs(output_path)
 
    file_name = init_logger(output_path)
    weights_path = f"{output_path}/{file_name}_weights.pt"

    logger.info(f"Model - GUNet - Graph - {model_label} - Epochs - {str(num_epochs)} - Images - {str(N_IMGS)}")
 
 
    # build graph
    # graph = build_graph(scan, graph_mode, axial)
    hier = build_hierarchy(scan, levels=3, mode=graph_mode, axial=axial, pool_planes=True).to(device)
    logger.info(hier.summary())
    logger.info(f"Wrap check (best should be ~adjacent_views): {check_wrap(scan)}")

    # move the graph tensors (edge_index, edge_weight, edge_flip) to the GPU once
    # graph_kwargs = {k: (v.to(device) if torch.is_tensor(v) else v)
    #                 for k, v in graph.as_kwargs().items()}
 
    # build dataset
    synthetic_dataset = RandomEllipsoids(
        data_device,
        projector=scan.proj,
        n_imgs=N_IMGS,
        noise_interval=NOISE_INTERVAL,
        kernel_size=KERNEL_SIZE,
        sigma=SIGMA,
        seed=seed
    )
    data_loader = DataLoader(synthetic_dataset, batch_size=BATCH_SIZE, shuffle=False)
 
    # model = GLMNetwork(c_hidden=16,
    #                    kernel_size=7,
    #                    num_modules=3).to(device)
    model = GUNet(in_channels=1, 
                  out_channels=1, 
                  num_levels=3, 
                  features_start=16).to(device)
 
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
                          max_lr=5*LEARNING_RATE,  # taken from Simone's implementation
                          steps_per_epoch=len(data_loader),
                          epochs=num_epochs)
 
 
    loss_fn = nn.MSELoss()
    early_stopper = EarlyStopper(patience=20)
 
    # float16 autocast + GradScaler only on CUDA; plain float32 on CPU
    use_amp = device.type == "cuda"
    scaler = torch.amp.GradScaler("cuda", growth_interval=10, enabled=use_amp)
 
    x_sl, x_noisy_sl, img_sl = get_shepp_logan_sino(scan, device)
 
    def eval_shepp_logan(epoch_number):
        x_pred_sl = denoise_single(model, x_noisy_sl, hier)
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
                      num_epochs, output_path, n_imgs, sl_loss=sl_loss, running_loss=running_loss, epoch_number=epoch_number)

    val_dataset = RandomEllipsoids(data_device, projector=scan.proj, n_imgs=100, noise_interval=NOISE_INTERVAL,
                               kernel_size=KERNEL_SIZE, sigma=SIGMA, seed=seed + 1, fixed=True)
    val_loader = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
    
    @torch.no_grad()
    def val_loss():
        model.eval()
        total = 0.0
        for sino_noisy, sino_clean, _ in val_loader:
            pred = model(sino_noisy.to(device).float().unsqueeze(1), hier).squeeze(1)
            total += loss_fn(pred, sino_clean.to(device).float()).item()
        model.train()
        return total / len(val_loader)

    min_val_loss = float('inf')
    
    for epoch in tqdm(range(num_epochs)):
        model.train()
        running_loss = 0.0

        logger.debug(
            f"{epoch + 1}/{num_epochs} - vram {get_vram()}"
        )
 
        for batch, data in enumerate(data_loader):
            sino_noisy, sino_clean, img = data              # each sino is (B, R, V, P)
            sino_noisy = sino_noisy.to(device).float().unsqueeze(1)    # sino -> (B, 1, R, V, P)
            sino_clean = sino_clean.to(device).float()
 
            # Zero the parameter gradients
            optimizer.zero_grad(set_to_none=True)
 
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                # Forward pass
                # x_pred = model(sino_noisy, **graph_kwargs)
                x_pred = model(sino_noisy, hier)
                loss = loss_fn(x_pred.squeeze(1), sino_clean)
 
            # Backward pass
            scaler.scale(loss).backward()
 
            # Gradient norm clipping - unscale before clipping, so max_norm applies to the true gradients
            scaler.unscale_(optimizer)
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
        curr_val_loss = val_loss()
        logger.info(f"Epoch {epoch}, Loss: {running_loss:.6f}, Validation Loss: {curr_val_loss:.6f}")
        if curr_val_loss < min_val_loss:
            min_val_loss = curr_val_loss
            torch.save(model.state_dict(), f"{output_path}/{file_name}_best_val_weights.pt")            

        if epoch % 5 == 0:
            eval_shepp_logan(epoch)

        if USE_EARLY_STOPPING and epoch > 20:
            if early_stopper.early_stop(running_loss, model, weights_path):
                print("Early stopping activated!")
                break
 
    # final evaluation
    eval_shepp_logan(epoch)

    logger.debug(f"Saving model - vram {get_vram()}")
    torch.save(model.state_dict(), weights_path)
    logger.debug(f"Finished - vram {get_vram()}")

 
if __name__ == "__main__":
    force_cpu = False

    try:
        # Check which device is available and set it accordingly
        if force_cpu:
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
 
    num_epochs = 100
    n_imgs = 500
 
    parser = argparse.ArgumentParser()
    parser.add_argument('--graph_mode', type=str, default='all', choices=['all', *MODES],
                        help="which graph to train on; 'all' trains one model per graph")
    parser.add_argument('--axial', type=str, default='all', choices=['all', *AXIAL],
                    help="which axial mode to train on, either shift, interleave, or both; 'all' trains one model per axial mode")
    args = parser.parse_args()
 
    modes = MODES if args.graph_mode == 'all' else (args.graph_mode,)
    axial_modes = AXIAL if args.axial == 'all' else (args.axial,)
    for mode in modes:
        if mode in ("axial", "plane"):
            for axial in axial_modes:
                train(device, num_epochs=num_epochs, n_imgs=n_imgs, graph_mode=mode, axial=axial)
        else:
            train(device, num_epochs=num_epochs, n_imgs=n_imgs, graph_mode=mode)
