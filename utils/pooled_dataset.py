"""
Fast training data: a pool of clean ellipsoid phantoms drawn once, reused with augmentation.
Physical units: phantoms are defined in a cube of `box_mm` mm and blurred with a Gaussian of
`blur_sigma_mm` mm, so the same seed gives the same physical object on every scanner.

    1. load_or_make_pool(): draw N phantoms ONCE with the exact RandomEllipsoids code
       (same distribution: phantom_space cube in mm on the scanner's voxel grid), in parallel
       on CPU workers, and cache them to disk together with the settings used.
    2. PooledEllipsoids: every access picks a pool phantom, applies a random in-plane rotation /
       flip (8 variants) and an axial flip (x2), then blur (mm) + projection + Poisson noise on
       the fly, with a fresh noise level each time. Returns (sino_noisy, sino_clean, image_blur),
       exactly like RandomEllipsoids, so the training loop does not change.

Deterministic: every sample is seeded by (seed, epoch, index), so every experiment sees the
same sequence; call dataset.set_epoch(epoch) at the start of each epoch.
fixed=True (validation): image i is pool[i] without augmentation, same noise every epoch; it is
then identical to RandomEllipsoids(..., seed=seed, fixed=True)[i] up to the noise draw.

Put this file in utils/ (utils/pooled_dataset.py). Needs phantom_space and blur_mm from
utils/training_utils.py.
"""
import multiprocessing as mp
import os
import time
from types import SimpleNamespace

import numpy as np
import torch
from torch.utils.data import Dataset

from utils.training_utils import blur_mm

POOL_VERSION = 2          # bump when the phantom definition changes, so old pools are rebuilt


# --------------------------------------------------------------------------- #
# Pool of clean phantoms
# --------------------------------------------------------------------------- #
def _draw_phantom(job):
    """Worker: one phantom with RandomEllipsoids.generate_3d_ellipsoids (CPU, no projector)."""
    from utils.dataset import RandomEllipsoids
    from utils.training_utils import phantom_space
    seed, i, shape, voxel_size, box_mm, n_shapes, axes_scale, negative_scale = job
    ns = SimpleNamespace(
        rng=np.random.default_rng((seed, i)),                    # same seeding as RandomEllipsoids(fixed=True)
        n_shapes=n_shapes, axes_scale=axes_scale, negative_scale=negative_scale,
        space=phantom_space(voxel_size, shape, box_mm),
        axes_len=tuple(shape), device=torch.device("cpu"),
    )
    return RandomEllipsoids.generate_3d_ellipsoids(ns).numpy()


def load_or_make_pool(path, n, shape, seed, workers=None, voxel_size=None, box_mm=80.0,
                      n_shapes=10, axes_scale=0.3, negative_scale=0.5):
    """(n, W, D, H) float32 tensor of clean, unblurred phantoms, cached at `path`.
    The cache stores the settings it was made with and is rebuilt if any of them differ.
    Defaults match RandomEllipsoids, so the phantoms follow the same distribution."""
    if voxel_size is None:
        raise ValueError("voxel_size is required (e.g. scan.VOXEL_SIZE) for phantoms in mm")
    shape = tuple(int(s) for s in shape)
    meta = dict(version=POOL_VERSION, seed=int(seed), shape=shape, voxel_size=[float(v) for v in voxel_size],
                box_mm=float(box_mm), n_shapes=n_shapes, axes_scale=axes_scale, negative_scale=negative_scale)

    if os.path.exists(path):
        cached = torch.load(path, weights_only=False)
        if isinstance(cached, dict) and cached.get("meta") == meta and cached["pool"].shape[0] >= n:
            return cached["pool"][:n]
        print(f"Pool at {path} was made with other settings or is too small: regenerating")

    workers = workers or max(1, min(16, (os.cpu_count() or 2) - 1))
    jobs = [(int(seed), i, shape, meta["voxel_size"], meta["box_mm"], n_shapes, axes_scale, negative_scale)
            for i in range(n)]
    print(f"Drawing {n} phantoms with {workers} CPU worker(s) (one-off, cached to {path})...")
    t0 = time.time()
    if workers == 1:
        imgs = [_draw_phantom(j) for j in jobs]
    else:
        with mp.get_context("spawn").Pool(workers) as p:      # spawn: safe after CUDA initialisation
            imgs = p.map(_draw_phantom, jobs, chunksize=max(1, n // (workers * 4)))
    pool = torch.from_numpy(np.stack(imgs)).float()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    torch.save({"pool": pool, "meta": meta}, path)
    print(f"  done in {time.time() - t0:.0f} s ({pool.numel() * 4 / 1e9:.2f} GB)")
    return pool


# --------------------------------------------------------------------------- #
# Dataset
# --------------------------------------------------------------------------- #
class PooledEllipsoids(Dataset):
    def __init__(self, 
                 pool: torch.Tensor, 
                 projector, device, n_imgs, noise_interval=(0.1, 1.2), blur_sigma_mm=2.0,
                 seed=0, fixed=False, augment=True):
        self.seed, self.fixed = seed, fixed
        self.augment = augment and not fixed    # only augment in training, not validation

        self.device = device
        self.projector = projector
        self.pool = pool

        # Image parameters
        self.n_imgs = n_imgs
        self.voxel_size = [float(v) for v in projector.voxel_size]       # (W, D, H) in mm
        self.blur_sigma_mm = blur_sigma_mm
        self.noise_interval = noise_interval

        self.epoch = 0
        
        if fixed and n_imgs > len(pool):
            raise ValueError(f"fixed dataset needs n_imgs <= pool size ({n_imgs} > {len(pool)})")
        # in-plane rotations are only physically correct for square images with square voxels
        W, _, H = pool.shape[1:]
        self.can_rotate = W == H and abs(self.voxel_size[0] - self.voxel_size[2]) < 1e-6

    def set_epoch(self, epoch: int):
        self.epoch = epoch

    def __len__(self):
        return self.n_imgs

    def _seed(self, idx):
        key = [self.seed, idx] if self.fixed else [self.seed, self.epoch, idx]
        return int(np.random.SeedSequence(key).generate_state(1)[0])

    def __getitem__(self, idx):
        s = self._seed(idx)
        rng = np.random.default_rng(s)
        gen = torch.Generator(device=self.device).manual_seed(s)

        # generate index to select from pool
        j = idx if self.fixed else int(rng.integers(len(self.pool)))
        image = self.pool[j].to(self.device)                                 # (W, D, H), clean

        if self.augment:
            if self.can_rotate:
                image = torch.rot90(image, int(rng.integers(4)), dims=(0, 2))  # in-plane rotation
            if rng.random() < 0.5:
                image = image.flip(0)                                           # in-plane reflection
            if rng.random() < 0.5:
                image = image.flip(1)                                           # axial reflection

        # Same blur (mm), projection and noise as RandomEllipsoids.generate_shapes
        # Apply Gaussian blur to the image
        image_blur = blur_mm(image, self.voxel_size, self.blur_sigma_mm)

        # Project the ellipsoids to generate the sinogram
        sino_blur = self.projector(image_blur)

        # Add Poisson noise to the sinogram
        if self.noise_interval[1] > 0:
            noise_level = rng.uniform(*self.noise_interval)
            # Clamp the sinogram to be non-negative
            sino_noisy = torch.clamp_min(sino_blur, 0)
            # Add Poisson noise
            sino_noisy = torch.poisson(sino_noisy / noise_level, generator=gen) * noise_level
        else:
            sino_noisy = sino_blur
        
        return sino_noisy, sino_blur, image_blur