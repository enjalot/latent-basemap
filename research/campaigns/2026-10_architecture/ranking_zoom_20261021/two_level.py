"""A discrete source-conditioned detail branch with an exact frozen overview."""
import torch
from torch import nn


class DiscreteSourceResidual(nn.Module):
    """Two explicit levels; level 1 is also the matched static-residual control.

    With only one trained detail level, adding a selector cannot establish a
    conditioning advantage: f(x, 1) is exactly b(x) + r(x). Keep that equivalence
    visible when interpreting future experiments. No intermediate-level or
    continuous-zoom behavior is claimed by this adapter.
    """
    def __init__(self, overview: nn.Module, detail: nn.Module):
        super().__init__()
        self.overview = overview.requires_grad_(False).eval()
        self.detail = detail

    def train(self, mode=True):
        super().train(mode)
        self.overview.eval()
        return self

    def forward(self, source, level=0):
        if not isinstance(level, int) or level not in (0, 1):
            raise ValueError('Only discrete overview level 0 and detail level 1 are qualified')
        with torch.no_grad():
            coarse = self.overview(source)
        if level == 0:
            # Avoid even a zero-valued addition: preserve the exact base output.
            return coarse
        residual = self.detail(source)
        if residual.shape != coarse.shape:
            raise ValueError('Detail branch must retain the overview output dimensions')
        return coarse + residual
