import torch
from einops.layers.torch import Rearrange
from parallelproj import RegularPolygonPETProjector
from torch import nn
from models.torch_projection_layer import TorchProjectionLayer

class LPD(nn.Module):
    """The Learned Primal-Dual (LPD) algorithm. Adapted from Simone Bonino's implementation"""

    def __init__(
        self,
        n_iter: int,
        projector: RegularPolygonPETProjector,
        primal_layers: nn.ModuleList,
        dual_layers: nn.ModuleList,
        normalization_value: float = 1.0,
        use_3d: bool = False,
    ):
        """Initialise the LPD algorithm.

        Args:
            n_iter: int,
                The number of iterations.
            projector: RegularPolygonPETProjector)
                Projector for the defined PET scanner.
            primal_layers: nn.ModuleList,
                The primal layers.
            dual_layers: nn.ModuleList,
                The dual layers.
            normalization_value: float, optional,
                The normalization value for the projector. Defaults to 1.0.
            use_3d: bool, optional,
                Whether to use 3D tensors. Defaults to False.
        """
        super().__init__()

        # Store parameters as class variables
        self.n_iter = n_iter
        self.projector = projector
        self.primal_layers = primal_layers              # Lambda
        self.dual_layers = dual_layers                  # Xi
        self.normalization_value = normalization_value
        self.use_3d = use_3d

        # TODO:
        self.dual_shape = self.projector.out_shape

        # Define the projector layer
        self.proj_layer = TorchProjectionLayer.apply

        # Rearrange layers to convert between 2D and 3D tensors in the Primal and Dual spaces
        self._to2D_primal = Rearrange("b c h s w -> (b s) c h w")
        self._to3D_primal = Rearrange("(b s) c h w -> b c h s w", s=self.dual_shape[-1])

        self._to2D_dual = Rearrange("b c h w s -> (b s) c h w")
        self._to3D_dual = Rearrange("(b s) c h w -> b c h w s", s=self.dual_shape[-1])

    def forward(self, g: torch.Tensor) -> torch.Tensor:
        """Run the LPD algorithm.

        Args:
            g: torch.Tensor
                The input sinogram.

        Returns:
            torch.Tensor
                The reconstructed image.
        """

        # Initialise the primal and dual variables
        # h_0 = Xi_0(g)
        # f_0 = Lambda_0( A^*(h_0) / ||A||^2  )
        if self.use_3d:
            h = self.dual_layers[0](g)
            f = self.primal_layers[0](
                self.proj_layer(h.float(), self.projector, use_adjoint=True) / self.normalization_value
            )
        else:
            h = self._to3D_dual(self.dual_layers[0](self._to2D_dual(g)))
            f = self._to3D_primal(self.primal_layers[0](
                self._to2D_primal(
                    self.proj_layer(h.float(), self.projector, use_adjoint=True) / self.normalization_value
                )
            ))

        # Create lists to concatenate the variables at each iteration
        sinos = [g, h]
        images = [f]

        # Run the LPD algorithm for the specified number of iterations
        for i in range(1, self.n_iter):

            # Dual concatenation and update
            h_f = self.proj_layer(f.float(), self.projector, use_adjoint=False)
            sinos.append(h_f)

            if self.use_3d:
                h += self.dual_layers[i](torch.cat(sinos, dim=1))

            else:
                h += self._to3D_dual(
                    self.dual_layers[i](self._to2D_dual(torch.cat(sinos, dim=1)))
                )

            # Primal concatenation and update
            f_g = self.proj_layer(h.float(), self.projector, use_adjoint=True) / self.normalization_value
            images.append(f_g)

            if self.use_3d:
                f += self.primal_layers[i](torch.cat(images, dim=1))
            else:
                f += self._to3D_primal(
                    self.primal_layers[i](self._to2D_primal(torch.cat(images, dim=1)))
                )

            # Update the last elements of the lists
            sinos[-1] = h
            images[-1] = f

        return f.squeeze(1)