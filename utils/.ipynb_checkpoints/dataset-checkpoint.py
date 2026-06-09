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
from utils.graph_builder import GraphBuilder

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
                The interval for the Poisson noise. Defaults to (0.0, 1.0) (no noise).
            kernel_size: int, optional
                The size of the Gaussian blur kernel. Defaults to 5.
            sigma: float, optional
                The standard deviation of the Gaussian blur kernel. Defaults to 2.0.
        """

        self.device = device
        self.projector = projector

        # Image parameters
        self.n_imgs = n_imgs
        
        diag_ceil = int(np.ceil(diag))
        self.space = odl.uniform_discr([0]*3, [diag_ceil]*3, [diag_ceil]*3, dtype='float32')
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

    
    def __getitem__(self, _) -> tuple:
        """Generates a single 3D random ellipsoid phantom.

        Args:
            _ (int): The index of the image to generate.

        Returns:
            Tuple: The generated sinogram and the image tensors.
        """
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

        num = np.random.poisson(self.n_shapes)
        value = np.random.rand(num)
        angles = np.random.rand(dim, num) * 2 * np.pi
        centers = np.random.rand(dim, num) - 0.5
        axes = np.random.exponential(scale=self.axes_scale, size=(dim, num))


        ellipsoid_params = np.vstack((value, axes, centers, angles)).T
        ellipsoids = odl.phantom.geometric.ellipsoid_phantom(self.space, ellipsoid_params).asarray()

        if self.negative_scale is not None:
            value = np.random.rand(num)
            angles = np.random.rand(dim, num)* 2 *np.pi
            centers = np.random.rand(dim, num) - 0.5
            axes = np.random.exponential(scale=self.axes_scale * self.negative_scale, size=(dim, num))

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
        image_blur = F.gaussian_blur(
            image,
            kernel_size=[self.kernel_size, self.kernel_size],
            sigma=[self.sigma, self.sigma],
        )

        # Project the ellipsoids to generate the sinogram
        sino_blur = self.projector(image_blur)

        # Add Poisson noise to the sinogram
        if self.noise_interval[1] > 0:
            noise_level = np.random.uniform(*self.noise_interval)
            # Clamp the sinogram to be non-negative
            sino_noisy = torch.clamp_min(sino_blur, 0)
            # Add Poisson noise
            sino_noisy = torch.poisson(sino_noisy / noise_level) * noise_level

        return (sino_noisy, sino_blur, image_blur)


class GraphEllipsoids(GraphDataset):
    def __init__(self, base_dataset: Dataset, graph_builder: GraphBuilder, include_global=False):
        self.base: Dataset = base_dataset
        self.graph_builder: GraphBuilder = graph_builder
        self.include_global: bool = include_global

    def len(self):
        return len(self.base)

    def _sino_to_graph(self, sino):
        R, V, P = sino.shape
        N = V * P               # node features

        x = sino.permute(1, 2, 0).reshape(N, R)

        data = Data(
            x=x,
            edge_index=self.graph_builder.local_edge_index,
            edge_weight=self.graph_builder.local_edge_weight
        )

        # optional global graph
        if self.include_global is not None:
            data.global_edge_index = self.graph_builder.global_edge_index
            data.global_edge_weight = self.graph_builder.global_edge_weight

        return data

    def get(self, idx):
        sino_noisy, sino_clean, _ = self.base[idx]

        data = self._sino_to_graph(sino_noisy)
        data.y = sino_clean.permute(1, 2, 0).reshape(-1, sino_clean.shape[0])

        return data