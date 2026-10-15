import numpy as np
import torch
import odl
from models.torch_projection_layer import TorchProjectionLayer 
from parallelproj import RegularPolygonPETProjector
from typing import Literal

from torchvision import transforms
from torch.utils.data import Dataset	
from torchvision.transforms import functional as F
from torch_geometric.data import Dataset as GraphDataset, Data

from utils.training_utils import gaussian_blur_3d, phantom_space, blur_mm

import os

class RandomEllipsoids(Dataset):
    def __init__(
        self,
        device: torch.device,
        projector: RegularPolygonPETProjector,
        n_imgs: int,
        n_shapes: int = 10,
        diag: int = 200,
        axes_scale: float = 0.3,
        negative_scale: float | None = 0.5,
        noise_interval: tuple = (0.1, 1.2),
        kernel_size: int = 5,
        sigma: float = 2.0,
        seed: int = 0,
        fixed: bool = False,
        phantom_box_mm: float = 80.0,
        blur_sigma_mm: float = 2.0
    ):
        """Initialise the MixedShapes dataset.

        Args:
            device: torch.device)
                The device to use.
            projector: RegularPolygonPETProjector)
                The projector to use for the dataset.
            n_imgs: int
                The number of objects to generate.
            n_shapes: int, optional
                The number of shapes to generate in the image. Defaults to 10.
            noise_interval: tuple, optional
                The interval for the Poisson noise. Defaults to (0.1, 1.2) (no noise).
            kernel_size: int, optional
                The size of the Gaussian blur kernel. Defaults to 5.
            sigma: float, optional
                The standard deviation of the Gaussian blur kernel. Defaults to 2.0.
        """
        self.seed, self.fixed = seed, fixed
        self.rng = np.random.default_rng(seed)
        self.torch_gen = torch.Generator(device=device).manual_seed(seed)
        
        self.device = device
        self.projector = projector

        # Image parameters
        self.n_imgs = n_imgs

        self.voxel_size = [float(v) for v in projector.voxel_size]       # (W, D, H) in mm
        self.blur_sigma_mm = blur_sigma_mm
        self.space = phantom_space(self.voxel_size, projector.in_shape, phantom_box_mm)
        
        # diag_ceil = int(np.ceil(diag))
        # self.space = odl.uniform_discr([0]*3, [diag_ceil]*3, [diag_ceil]*3, dtype='float32')
        self.axes_len = self.projector.in_shape
        
        self.axes_scale = axes_scale
        self.negative_scale = negative_scale
        

        # Shapes parameters
        self.n_shapes = n_shapes

        # Noise parameters
        self.noise_interval = noise_interval

        # Guassian blur
        self.kernel_size = kernel_size
        self.sigma = sigma

    
    def __getitem__(self, idx) -> tuple:
        """Generates a single 3D random ellipsoid phantom.

        Args:
            _ (int): The index of the image to generate.

        Returns:
            Tuple: The generated sinogram and the image tensors.
        """
        if self.fixed:   # sample idx is identical every time it is loaded
            self.rng = np.random.default_rng((self.seed, idx))
            self.torch_gen = torch.Generator(device=self.device).manual_seed(self.seed * 1_000_003 + idx)
        
        sino_noisy, sino_clean, img = self.generate_shapes()

        return sino_noisy, sino_clean, img

    def __len__(self) -> int:
        """Returns the number of images in the dataset.

        Returns:
            int: Number of images in the dataset.
        """
        return self.n_imgs
    
    def generate_3d_ellipsoids(self):
        dim = 3

        num = self.rng.poisson(self.n_shapes)
        value = self.rng.random(num)
        angles = self.rng.random((dim, num)) * 2 * np.pi
        centers = self.rng.random((dim, num)) - 0.5
        axes = self.rng.exponential(scale=self.axes_scale, size=(dim, num))


        ellipsoid_params = np.vstack((value, axes, centers, angles)).T
        ellipsoids = odl.phantom.geometric.ellipsoid_phantom(self.space, ellipsoid_params).asarray()

        if self.negative_scale is not None:
            value = self.rng.random(num)
            angles = self.rng.random((dim, num))* 2 *np.pi
            centers = self.rng.random((dim, num)) - 0.5
            axes = self.rng.exponential(scale=self.axes_scale * self.negative_scale, size=(dim, num))

            ellipsoid_params = np.vstack((value, axes, centers, angles)).T
            negative_ellipsoids = -odl.phantom.geometric.ellipsoid_phantom(self.space, ellipsoid_params).asarray()
            ellipsoids = np.maximum(ellipsoids + negative_ellipsoids, 0)

        start_idx = [(ellipsoids.shape[i] - self.axes_len[i]) // 2 for i in range(dim)]
        end_idx = [start_idx[i] + self.axes_len[i] for i in range(dim)]

        center = torch.tensor(ellipsoids[tuple(slice(start_idx[i], end_idx[i]) for i in range(dim))],
                              device=self.device, 
                              dtype=torch.float32,)
        
        if torch.max(center) != 0:
            center = center/torch.max(center)
        
        return center

    def generate_shapes(self) -> tuple:
        """Generate a single 3D random shape.

        Returns:
            Tuple: The generated sinogram, image, label map tensors and the labels mapping dict.
        """

        # Generate ellipsoids
        image = self.generate_3d_ellipsoids()

        # Apply Gaussian blur to the image
        image_blur = blur_mm(image, self.voxel_size, self.blur_sigma_mm)

        # Project the ellipsoids to generate the sinogram
        sino_blur = self.projector(image_blur)

        # Add Poisson noise to the sinogram
        if self.noise_interval[1] > 0:
            noise_level = self.rng.uniform(*self.noise_interval)
            # Clamp the sinogram to be non-negative
            sino_noisy = torch.clamp_min(sino_blur, 0)
            # Add Poisson noise
            sino_noisy = torch.poisson(sino_noisy / noise_level, generator=self.torch_gen) * noise_level
        else:
            sino_noisy = sino_blur

        return (sino_noisy, sino_blur, image_blur)
