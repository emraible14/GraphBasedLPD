from typing import Type

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint
 
from models.glm import GLMModule
 
 
# --------------------------------------------------------------------------- #
# Pooling / unpooling over the node axis of x (B, N, C, R)
# --------------------------------------------------------------------------- #
def graph_pool(x: torch.Tensor, assign: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """Mean over clusters: (B, N, C, R) -> (B, Nc, C, R). assign: (N,), counts: (Nc,)."""
    out = x.new_zeros((x.shape[0], counts.numel(), *x.shape[2:])).index_add_(1, assign, x)
    return out / counts.to(x.dtype).view(1, -1, 1, 1)
 
 
def graph_unpool(xc: torch.Tensor, assign: torch.Tensor) -> torch.Tensor:
    """Broadcast back: (B, Nc, C, R) -> (B, N, C, R); each fine node copies its cluster."""
    return xc.index_select(1, assign)
 
 
def _conv_nodes(conv: nn.Module, x: torch.Tensor) -> torch.Tensor:
    """Apply a Conv1d to every node row: (B, N, C, R) -> (B, N, C', R)."""
    B, N, C, R = x.shape
    return conv(x.reshape(B * N, C, R)).reshape(B, N, -1, R)
 
 
# --------------------------------------------------------------------------- #
# Model
# --------------------------------------------------------------------------- #
class GUNet(nn.Module):
    """G-UNet: a U-Net over the sinogram graph, built from GLM modules.
 
    Encoder levels run GLM blocks on progressively coarser graphs (views pooled in
    pairs, optionally planes pooled michelogram-style; see sino_graph.build_hierarchy).
    The radial axis is never pooled, so every level keeps all R bins.
    
        pooling    mean over each cluster of nodes (mashing averages counts)
        unpooling  broadcast: every fine node copies its cluster's value, followed
                by a 1x1 Conv1d (channel reduction), the skip concat, and GLM
                blocks on the fine graph that smooth the blockiness away
    """
 
    def __init__(
            self, 
            in_channels: int = 1, 
            out_channels: int = 1, 
            num_levels: int = 3, 
            modules_per_block: int = 2, 
            features_start: int = 16,
            kernel_size: int = 7,
            final_activation: Type[nn.Module] = nn.ReLU,
            checkpointing: bool = False,
            cached: bool = False,
            norm_groups: int = 0
    ) -> None:
        """Initialize the GUNet.
 
        Args:
            in_channels: int,
                The number of input channels.
            out_channels: int, optional,
                The number of output channels. Defaults to 1.
            num_levels: int, optional, 
                The number of levels in the U-Net. Defaults to 3.
            modules_per_block: int, optional
                GLM modules per encoder/decoder level and in the bottleneck
            kernel_size: int, option      
                The radial Conv1d kernel size inside the GLM modules. Defaults to 7
            final activation: nn.Module, optional
                The final activation function, can be None. Defaults to nn.ReLU to produce non-negative sino
        """
        
        super().__init__()

        if num_levels < 1 or modules_per_block < 1:
            raise ValueError("num_levels and modules_per_block must be >= 1")
        
        self.num_levels = num_levels
        self.modules_per_block = modules_per_block
        self.features_start = features_start
        self.kernel_size = kernel_size
        self.final_activation = final_activation() if final_activation is not None else None
        self.checkpointing = checkpointing
        self.cached = cached
        self.norm_groups = norm_groups

        # Encoder 
        self.encoders = nn.ModuleList()
        in_channels_ = in_channels
        for i in range(num_levels):
            # number of channels doubles in each iteration
            out_channels_ = features_start * 2**i
            self.encoders.append(self._block(in_channels_, out_channels_))

            in_channels_ = out_channels_

        # Bottleneck
        out_channels_ = features_start * 2**num_levels
        self.bottleneck = self._block(in_channels_, out_channels_)
        
        # Decoder and upsampler
        self.decoders = nn.ModuleList()
        self.upsamplers = nn.ModuleList()
        in_channels_ = out_channels_
        for i in range(num_levels - 1, -1, -1):
            out_channels_ = features_start * 2**i

            self.decoders.append(self._block(in_channels_, out_channels_))
            self.upsamplers.append(nn.Conv1d(in_channels_, out_channels_, kernel_size=1))

            in_channels_ = out_channels_

        # Final layer
        self.final_conv = nn.Conv1d(features_start, out_channels, kernel_size=1)
 
    def _run_block(self, block, x, graph):
        """Run GLM modules on one graph level. With checkpointing, each module's
        intermediates are dropped after forward and recomputed in backward:
        much less memory, about 30% more time, identical gradients."""
        kw = graph.as_kwargs()
        use_ckpt = self.checkpointing and self.training and torch.is_grad_enabled()
        for module in block:
            x = checkpoint(module, x, use_reentrant=False, **kw) if use_ckpt else module(x, **kw)
        return x
    
    def _block(self, in_channels: int, out_channels: int) -> nn.ModuleList:
        """Creates a block of GLM layers.

        Args:
            in_channels (int): Number of input channels.
            out_channels (int): Number of output channels.

        Returns:
            nn.ModuleList: The GLM block.
        """
        return nn.ModuleList([
                    GLMModule(
                        c_in=in_channels if i == 0 else out_channels, 
                        c_out=out_channels, 
                        kernel_size=self.kernel_size,
                        add_self_loops=True,
                        cached=self.cached,
                        norm_groups=self.norm_groups,
                    ) for i in range(self.modules_per_block)
                ])
 
    def forward(self, x: torch.Tensor, hier) -> torch.Tensor:
        if hier.levels != self.num_levels:
            raise ValueError(f"hierarchy has {hier.levels} levels, model expects {self.num_levels}")
        
        B, C, R, V, P = x.shape
        if V * P != hier.graphs[0].num_nodes:
            raise ValueError(f"sinogram has {V}x{P} view-plane nodes, "
                             f"graph has {hier.graphs[0].num_nodes}")
        
        x = x.permute(0, 3, 4, 1, 2).reshape(B, V * P, C, R)
 
        # Encoder path
        encoder_list = []
        for level, encoder in enumerate(self.encoders):
            x = self._run_block(encoder, x, hier.graphs[level])
            encoder_list.append(x)

            # reduce graph resoltuion
            x = graph_pool(x, hier.assign[level], hier.counts[level])
 
        # Bottleneck
        x = self._run_block(self.bottleneck, x, hier.graphs[self.num_levels])
 
        # Decoder path
        for i, (upsampler, decoder) in enumerate(zip(self.upsamplers, self.decoders)):
            level = self.num_levels - 1 - i   
            x = graph_unpool(x, hier.assign[level])     # broadcast back out
            x = torch.relu(_conv_nodes(upsampler, x))   # reduce channels

            encoder_feature = encoder_list[-(i + 1)]
            x = torch.cat([x, encoder_feature], dim=2)
            x = self._run_block(decoder, x, hier.graphs[level])
 
        # Final layer
        x = _conv_nodes(self.final_conv, x)
        if self.final_activation is not None:
            x = self.final_activation(x)

        return x.reshape(B, V, P, -1, R).permute(0, 3, 4, 1, 2)
 
