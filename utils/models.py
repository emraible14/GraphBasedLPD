import array_api_compat.torch as xp
import torch
from parallelproj import RegularPolygonPETProjector
from torch import nn
from models.lpd import LPD
from models.unet import UNet2D

def get_LPD_Unet2D_model(
    device: torch.device,
    projector: RegularPolygonPETProjector,
    n_iter: int,
) -> torch.nn.Module:
    """The LPD model with 2D Unet layers in the primal and dual branches.

    Args:
        device (torch.device): The device to use.
        projector (RegularPolygonPETProjector): The projector.
        n_iter (int): The number of LPD iterations.

    Returns:
        torch.nn.Module: The model.
    """

    # Initialise the LPD model
    primal_layers = nn.ModuleList(
        [
            UNet2D(
                in_channels=i + 1,
                out_channels=1,
                num_layers=3,
                features_start=32,
                kernel_size=3,
                activation=nn.ReLU,
                normalization=nn.BatchNorm2d,
                dual=False,
            )
            for i in range(n_iter)
        ]
    )
    dual_layers = nn.ModuleList(
        [
            UNet2D(
                in_channels=(i + 1 if i == 0 else i + 2),
                out_channels=1,
                num_layers=3,
                features_start=32,
                kernel_size=3,
                activation=nn.ReLU,
                normalization=nn.BatchNorm2d,
                dual=True,
            )
            for i in range(n_iter)
        ]
    )

    # Calculate the normalization value
    norm_value = (projector.norm(xp, str(device))) ** 2

    # Initialise the full model
    model = LPD(
        n_iter=n_iter,
        projector=projector,
        primal_layers=primal_layers,
        dual_layers=dual_layers,
        normalization_value=norm_value,
    )

    return model
