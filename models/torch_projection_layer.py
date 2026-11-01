import torch
from parallelproj import RegularPolygonPETProjector


def _apply(projector: RegularPolygonPETProjector, x: torch.Tensor, adjoint: bool) -> torch.Tensor:
    """Run the projector (or its adjoint) on one volume, handling devices parallelproj
    does not support: MPS tensors are computed on the CPU and moved back."""
    x = x.detach()
    if x.device.type == "mps":
        x = x.cpu()
    return projector.adjoint(x) if adjoint else projector(x)


class TorchProjectionLayer(torch.autograd.Function):
    """Custom PyTorch layer to use parallelproj projections with PyTorch's autograd engine."""

    @staticmethod
    @torch.amp.custom_fwd(device_type="cuda", cast_inputs=torch.float32)
    def forward(
        ctx,
        x: torch.Tensor,
        projector: RegularPolygonPETProjector,
        use_adjoint: bool = False,
    ) -> torch.Tensor:
        """Forward pass of the autograd function.

        Args:
            ctx: context object, 
                Can be used to store information for the backward pass.
            x: torch.Tensor (batch_size, channels, in_shape),
                The input tensor. in_shape=img_shape if use_adjoint=True, else in_shape=sino_shape.
            projector: parallelproj.RegularPolygonPETProjector,
                Projector for the defined PET scanner.
            use_adjoint: bool, optional,
                Whether to use the adjoint operator. Defaults to False.

        Returns:
            torch.Tensor: (batch_size, channels, out_shape),
                Tho output tensor. out_shape=sino_shape if use_adjoint=True, else out_shape=img_shape.
        """

        # Disable materialization of gradients to save memory
        ctx.set_materialize_grads(False)

        # Save the projector and the use_adjoint flag to the context
        ctx.projector = projector
        ctx.use_adjoint = use_adjoint

        # Get the dimensions of the input tensor
        batch_size, channels, *_ = x.shape

        # Get the output shape of the operator
        output_shape = projector.in_shape if use_adjoint else projector.out_shape

        # Initialise the output tensor
        y = torch.zeros(
            (batch_size,) + (channels,) + output_shape,
            dtype=x.dtype,
            device=x.device,
        )

        # Apply the operator to each element of the input tensor
        for i in range(batch_size):
            for j in range(channels):
                y[i, j, ...] = _apply(projector, x[i, j, ...], use_adjoint).to(device=y.device, dtype=y.dtype)

        return y

    @staticmethod
    @torch.amp.custom_bwd(device_type="cuda")
    def backward(ctx, grad_output: torch.Tensor) -> tuple:
        """Backward pass of the autograd function.

        Args:
            ctx: context object,
                Can be used to obtain information from the forward pass.
            grad_output: torch.Tensor (batch_size, channels, out_shape)
                The gradient of the forward pass's output. out_shape=sino_shape if use_adjoint=True, else out_shape=img_shape.

        Returns:
            tuple: [torch.Tensor (batch_size, channels, in_shape), None, None]: 
                The gradient of the input tensor, None (no gradient for projector), None (no gradient for use_adjoint flag).
                in_shape=img_shape if use_adjoint=True, else in_shape=sino_shape.
        """
        grad_output = grad_output.float()

        # Get the projector and the use_adjoint flag from the context
        projector: RegularPolygonPETProjector = ctx.projector
        use_adjoint: bool = ctx.use_adjoint

        # Get the dimensions of the gradient tensor
        batch_size, channels, *_ = grad_output.shape

        # Get the input shape of the operator
        input_shape = projector.out_shape if use_adjoint else projector.in_shape

        # Initialise the gradient tensor
        x = torch.zeros(
            (batch_size,) + (channels,) + input_shape,
            dtype=grad_output.dtype,
            device=grad_output.device,
        )

        # Apply the adjoint operator to each element of the gradient tensor
        for i in range(batch_size):
            for j in range(channels):
                x[i, j, ...] = _apply(projector, grad_output[i, j, ...], not use_adjoint).to(
                    device=x.device, dtype=x.dtype)

        return x, None, None