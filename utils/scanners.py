import array_api_compat.torch as xp
import torch

import matplotlib.pyplot as plt

from parallelproj import (
    RegularPolygonPETLORDescriptor,
    RegularPolygonPETProjector,
    RegularPolygonPETScannerGeometry,
    SinogramSpatialAxisOrder,
)

SCANNERS = ['SmallPET', 'MiniPET', 'MiniPETSlab', 'MicroPET']

class Scanner:
    # just some default param values based on examples in parallelproj
    IMG_WIDTH: int = 40
    IMG_HEIGHT: int = 40
    IMG_DEPTH: int = 8

    RADIUS: float = 65.0
    NUM_SIDES: int = 12
    NUM_LOR_ENDPOINTS_PER_SIDE: int = 15
    LOR_SPACING: float = 2.3
    DISTANCE_BETWEEN_RINGS: float = 10
    NUM_RINGS: int = 5
    SYMMETRY_AXIS: int = 1

    # LOR parameters
    RADIAL_TRIM: int = 10
    MAX_RING_DIFFERENCE: int = 2

    # Projection parameters
    IMG_SHAPE: tuple = (IMG_WIDTH, IMG_DEPTH, IMG_HEIGHT)
    VOXEL_SIZE: tuple = (2.0, 2.0, 2.0)

    def __init__(self, device: torch.device):
        dev = str(device)
        
        self.scanner = RegularPolygonPETScannerGeometry(
            xp,
            dev,
            radius=self.RADIUS,
            num_sides=self.NUM_SIDES,
            num_lor_endpoints_per_side=self.NUM_LOR_ENDPOINTS_PER_SIDE,
            lor_spacing=self.LOR_SPACING,
            ring_positions=xp.linspace(
                -self.DISTANCE_BETWEEN_RINGS, self.DISTANCE_BETWEEN_RINGS, self.NUM_RINGS, device=dev,
            ),
            symmetry_axis=self.SYMMETRY_AXIS,
        )
        # Create the LOR descriptor - can be used to order all possible combinations of LOR endpoints into a sinogram with a radial, view and plane dimension.
        self.lor_desc = RegularPolygonPETLORDescriptor(
            self.scanner,
            radial_trim=self.RADIAL_TRIM,                   # defines the number of radial bins to be trimmed from the sinogram edges.
            max_ring_difference=self.MAX_RING_DIFFERENCE,   # defines the maximum ring (polygon) difference between of a valid LOR and 
            sinogram_order=SinogramSpatialAxisOrder.RVP,    # defines the order of the sinogram dimensions
        )

        # Create the projector - combines the scanner, LOR and image geometry, defined by the image shape, the voxel size, and the image origin
        self.proj = RegularPolygonPETProjector(
            self.lor_desc,
            img_shape=self.IMG_SHAPE,
            voxel_size=self.VOXEL_SIZE,
        )
    
    def visualize_scanner(self):
        fig = plt.figure(figsize=(8, 8), tight_layout=True)
        ax1 = fig.add_subplot(121, projection="3d")
        self.proj.show_geometry(ax1)
        plt.show()

    def tag(self):
        """Folder / pool name: e.g. SmallPETScanner_mrd2, MiniPETSlabScanner8_mrd0."""
        name = type(self).__name__
        if isinstance(self, MiniPETSlabScanner):
            name += str(self.NUM_RINGS)
        return f"{name}_mrd{self.MAX_RING_DIFFERENCE}"


class MiniPETScanner(Scanner):

    # MiniPet-3 Geometry parameters - taken from definitions in Simone Bonino's repo
    IMG_WIDTH: int = 147
    IMG_HEIGHT: int = 147
    IMG_DEPTH: int = 35

    RADIUS: float = 211 / 2 - 2
    NUM_SIDES: int = 12
    NUM_LOR_ENDPOINTS_PER_SIDE: int = 35
    LOR_SPACING: float = 211 * torch.pi / (NUM_LOR_ENDPOINTS_PER_SIDE * 12)
    DISTANCE_BETWEEN_RINGS: float = 20
    NUM_RINGS: int = IMG_DEPTH
    SYMMETRY_AXIS: int = 1

    # LOR parameters
    RADIAL_TRIM: int = 155
    MAX_RING_DIFFERENCE: int = 0

    # Projection parameters
    IMG_SHAPE: tuple = (IMG_WIDTH, IMG_DEPTH, IMG_HEIGHT)
    VOXEL_SIZE: tuple = (80 / IMG_WIDTH, 40 / IMG_DEPTH, 80 / IMG_HEIGHT)

    def __init__(self, device):
        super().__init__(device)


class SmallPETScanner(Scanner):
    """Small test scanner for comparing graph structures (local / shift / interleave / both)."""

    # Image: 40 x 17 x 40 voxels, 2 mm in-plane, 1 mm axial (half a ring pitch)
    IMG_WIDTH: int = 40
    IMG_HEIGHT: int = 40
    IMG_DEPTH: int = 17

    RADIUS: float = 60.0
    NUM_SIDES: int = 12
    NUM_LOR_ENDPOINTS_PER_SIDE: int = 12          # 144 endpoints/ring -> 72 views
    LOR_SPACING: float = 2.6                      # ~ side length (2R tan(pi/12) ~ 32 mm) / 12
    DISTANCE_BETWEEN_RINGS: float = 8.0           # rings at linspace(-8, 8, 9) -> 2 mm pitch
    NUM_RINGS: int = 9
    SYMMETRY_AXIS: int = 1

    RADIAL_TRIM: int = 30
    MAX_RING_DIFFERENCE: int = 2

    IMG_SHAPE: tuple = (IMG_WIDTH, IMG_DEPTH, IMG_HEIGHT)
    VOXEL_SIZE: tuple = (2.0, 1.0, 2.0)

    def __init__(self, device, max_ring_difference: int = None):
        if max_ring_difference is not None:
            self.MAX_RING_DIFFERENCE = max_ring_difference   # instance override, read by Scanner.__init__
        super().__init__(device)


class MicroPETScanner(SmallPETScanner):
    """SmallPET with finer image and detector sampling; rings and axial geometry unchanged
    (9 rings, 2 mm pitch, 1 mm axial voxels, so the plane coupling structure is the same).
    Image 60 x 60 x 17 voxels of 1.33 x 1 x 1.33 mm (same 80 mm field of view).
    Detector 16 LOR endpoints per polygon side: 192 per ring -> 96 views, radial bins ~0.87 mm."""

    IMG_WIDTH: int = 60
    IMG_HEIGHT: int = 60
    IMG_DEPTH: int = 17

    NUM_LOR_ENDPOINTS_PER_SIDE: int = 16          # 192 endpoints/ring -> 96 views
    LOR_SPACING: float = 2.0                      # ~ side length (2R tan(pi/12) ~ 32 mm) / 16
    RADIAL_TRIM: int = 41                         # 1 + 192 - 2*41 = 111 radial bins, same ~96 mm
                                                  # radial coverage as SmallPET (85 bins x 1.13 mm)

    IMG_SHAPE: tuple = (IMG_WIDTH, IMG_DEPTH, IMG_HEIGHT)
    VOXEL_SIZE: tuple = (80 / IMG_WIDTH, 1.0, 80 / IMG_HEIGHT)


class MiniPETSlabScanner(MiniPETScanner):
    """Central axial slab of MiniPET: identical in-plane geometry, ring pitch and voxel size,
    only `num_rings` rings / image slices (MRD 0, so planes are independent)."""

    def __init__(self, device, num_rings: int = 8):
        pitch = 2 * MiniPETScanner.DISTANCE_BETWEEN_RINGS / (MiniPETScanner.NUM_RINGS - 1)
        self.NUM_RINGS = self.IMG_DEPTH = num_rings
        self.DISTANCE_BETWEEN_RINGS = pitch * (num_rings - 1) / 2       # keep the ring pitch
        self.IMG_SHAPE = (self.IMG_WIDTH, num_rings, self.IMG_HEIGHT)
        self.VOXEL_SIZE = MiniPETScanner.VOXEL_SIZE                     # keep the voxel size
        super().__init__(device)


def get_scan(scan_type: str, data_device, slab_rings: int = 0): 
    if scan_type == 'SmallPET':
        scan = SmallPETScanner(data_device)
    elif scan_type == 'MiniPET':
        scan = MiniPETScanner(data_device)
    elif scan_type == 'MicroPET':
        scan = MicroPETScanner(data_device)
    elif scan_type == 'MiniPETSlab':
        scan = MiniPETSlabScanner(data_device, num_rings=slab_rings)
    else:
        print(f"Incorrect scanner {scan_type} passed. Defaulting to 'SmallPET'")   
        scan = SmallPETScanner(data_device)
    return scan
