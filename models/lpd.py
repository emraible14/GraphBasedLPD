from einops.layers.torch import Rearrange
from parallelproj import RegularPolygonPETProjector
import torch
from torch import nn
from torch.utils.checkpoint import checkpoint

from models.torch_projection_layer import TorchProjectionLayer
 
 
class GraphDual(nn.Module):
    """Lets LPD call a graph network as dual(x).
 
    GLMNetwork needs the graph tensors and GUNet needs the hierarchy at every call;
    this wrapper stores them so LPD can treat graph duals like any other network.
    Move the graph / hierarchy to the training device *before* wrapping
    (model.to(device) does not move them, they are not modules or buffers).
    """
 
    def __init__(self, net: nn.Module, graph=None, hier=None):
        super().__init__()
        if (graph is None) == (hier is None):
            raise ValueError("pass exactly one of graph (GLMNetwork) or hier (GUNet)")
        self.net, self.graph, self.hier = net, graph, hier
 
    def forward(self, x: torch.Tensor) -> torch.Tensor:      # x: (B, C, R, V, P)
        # with torch.autocast(device_type=x.device.type, enabled=False):
        #     x = x.float()                                    # input may be float16 from autocast
        if self.hier is not None:
            return self.net(x, self.hier)
        return self.net(x, **self.graph.as_kwargs())
 
 
class LPD(nn.Module):
    """The Learned Primal-Dual (LPD) algorithm. Adapted from Simone Bonino's implementation"""
    
    def __init__(
        self,
        n_iter: int,
        projector: RegularPolygonPETProjector,
        primal_layers: nn.ModuleList,
        dual_layers: nn.ModuleList,
        normalization_value: float = 1.0,
        primal_3d: bool = False,
        dual_3d: bool = False,
        checkpoint_dual_iters = (), 
        checkpoint_primal_iters = ()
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
            primal_3d: bool, optional,
                Primal networks take the full (B, C, W, D, H) volume (UNet3D). 
                Defaults to False - applied slice by slice over depth access (UNet2D)
            dual_3d: bool, optional,
                Dual networks take the full (B, C, R, V, P) sinogram (UNet3D, GLM, GUNet)
                Defaults to False - applied plane by plane (UNet2D)
        """
        super().__init__()

        self.n_iter = n_iter
        self.projector = projector
        self.primal_layers = primal_layers              # Lambda
        self.dual_layers = dual_layers                  # Xi
        self.normalization_value = normalization_value
        self.primal_3d = primal_3d
        self.dual_3d = dual_3d
        self.checkpoint_dual_iters = checkpoint_dual_iters
        self.checkpoint_primal_iters = checkpoint_primal_iters

        # Define the projector layer
        self.proj_layer = TorchProjectionLayer.apply

        img_depth = self.projector.in_shape[1]
        n_planes = self.projector.out_shape[-1]

        # Rearrange layers to convert between 2D and 3D tensors in the Primal and Dual spaces
        self._to2D_primal = Rearrange("b c h s w -> (b s) c h w")
        self._to3D_primal = Rearrange("(b s) c h w -> b c h s w", s=img_depth)

        self._to2D_dual = Rearrange("b c h w s -> (b s) c h w")
        self._to3D_dual = Rearrange("(b s) c h w -> b c h w s", s=n_planes)

    def _primal_apply(self, i: int, x: torch.Tensor) -> torch.Tensor:
        if self.primal_3d:
            return self.primal_layers[i](x)
        return self._to3D_primal(self.primal_layers[i](self._to2D_primal(x)))

    def _dual_apply(self, i: int, x: torch.Tensor) -> torch.Tensor:
        if self.dual_3d:
            return self.dual_layers[i](x)
        return self._to3D_dual(self.dual_layers[i](self._to2D_dual(x)))

    def _use_ckpt(self, ckpt_iters, i: int) -> bool:
        return self.training and torch.is_grad_enabled() and (i in ckpt_iters)
        # return flag and self.training and torch.is_grad_enabled()

    def _primal(self, i: int, x: torch.Tensor) -> torch.Tensor:
        """With checkpointing, only the input of each iteration's network is stored;
        its activations are recomputed in backward (one network at a time)."""
        if self._use_ckpt(self.checkpoint_primal_iters, i):
            return checkpoint(self._primal_apply, i, x, use_reentrant=False)
        return self._primal_apply(i, x)

    def _dual(self, i: int, x: torch.Tensor) -> torch.Tensor:
        if self._use_ckpt(self.checkpoint_dual_iters, i):
            return checkpoint(self._dual_apply, i, x, use_reentrant=False)
        return self._dual_apply(i, x)
 
    def _backproject(self, h: torch.Tensor) -> torch.Tensor:
        # A^*(h) / ||A||^2 
        return self.proj_layer(h.float(), self.projector, True) / self.normalization_value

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
        h = self._dual(0, g)
        f = self._primal(0, self._backproject(h))

        # Create lists to concatenate the variables at each iteration
        sinos = [g, h]
        images = [f]

        # Run the LPD algorithm for the specified number of iterations
        for i in range(1, self.n_iter):

            # Dual concatenation and update
            h_f = self.proj_layer(f.float(), self.projector, False)
            sinos.append(h_f)
            h = h + self._dual(i, torch.cat(sinos, dim=1))

            # Primal concatenation and update
            f_g = self._backproject(h)
            images.append(f_g)
            f = f + self._primal(i, torch.cat(images, dim=1))

            # Update the last elements of the lists
            sinos[-1] = h
            images[-1] = f

        return f.squeeze(1)