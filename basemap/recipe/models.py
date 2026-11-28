"""Checkpoint-compatible top-network architectures and CPU forward pass.

Extracted from ``basemap.legacy.coarse.{architectures,models}`` so ``basemap.recipe`` has no runtime
dependency on legacy packages. Supports both ``ResidualBottleneckMLP`` (the MONET "N6" top network)
and plain ``MLP`` checkpoints produced by ``basemap.legacy.pumap``.
"""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F


class MLP(nn.Module):
    """Plain multi-layer perceptron with ReLU activations."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2,
                 use_batchnorm: bool = False, use_dropout: bool = False, dropout_prob: float = 0.5):
        super().__init__()
        layers: list[nn.Module] = []
        in_dim = input_dim
        for _ in range(num_layers):
            layers.append(nn.Linear(in_dim, hidden_dim))
            if use_batchnorm:
                layers.append(nn.BatchNorm1d(hidden_dim))
            layers.append(nn.ReLU())
            if use_dropout:
                layers.append(nn.Dropout(dropout_prob))
            in_dim = hidden_dim
        layers.append(nn.Linear(in_dim, output_dim))
        self.model = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)


class ResidualBottleneckMLP(nn.Module):
    """Bottleneck MLP with residual blocks in the hidden bottleneck."""

    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 3,
                 neck_fraction: float = 0.75):
        super().__init__()
        neck_dim = int(hidden_dim * neck_fraction)
        self.proj_in = nn.Linear(input_dim, hidden_dim)
        self.down = nn.Sequential(nn.Linear(hidden_dim, neck_dim), nn.ReLU())
        self.blocks = nn.ModuleList([
            nn.Sequential(nn.Linear(neck_dim, neck_dim), nn.ReLU())
            for _ in range(max(num_layers - 1, 0))
        ])
        self.up = nn.Sequential(nn.Linear(neck_dim, hidden_dim), nn.ReLU())
        self.proj_out = nn.Linear(hidden_dim, output_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = F.relu(self.proj_in(x))
        x = self.down(x)
        for block in self.blocks:
            x = x + block(x)
        x = self.up(x)
        return self.proj_out(x)


def global_checkpoint(path: str, device: str = 'cpu') -> tuple[nn.Module, dict]:
    """Load a saved ``ResidualBottleneckMLP`` or ``MLP`` checkpoint in eval mode."""
    p = torch.load(path, map_location='cpu', weights_only=False)
    state = next((p[k] for k in ('model_state_dict', 'model', 'state_dict') if k in p and isinstance(p[k], dict)), None)
    if state is None and all(torch.is_tensor(x) for x in p.values()):
        state = p
    if state is None:
        raise ValueError('Unrecognized global checkpoint keys: ' + str(list(p)))
    if 'proj_in.weight' in state:
        width, indim = state['proj_in.weight'].shape
        outdim = state['proj_out.weight'].shape[0]
        depth = len({k.split('.')[1] for k in state if k.startswith('blocks.')}) + 1
        neck = state['down.0.weight'].shape[0] / width
        model: nn.Module = ResidualBottleneckMLP(indim, width, outdim, num_layers=depth, neck_fraction=neck)
    elif 'model.0.weight' in state:
        linear = [(int(k.split('.')[1]), v) for k, v in state.items() if k.startswith('model.') and k.endswith('.weight') and v.ndim == 2]
        linear.sort()
        width, indim = linear[0][1].shape
        outdim = linear[-1][1].shape[0]
        model = MLP(indim, width, outdim, num_layers=len(linear) - 1)
    else:
        raise ValueError('Unsupported global state: ' + str(list(state)[:10]))
    model.load_state_dict(state)
    info = dict(input_dim=indim, width=width, dimension=outdim, parameters=sum(v.numel() for v in model.parameters()))
    return model.to(device).eval(), info


@torch.no_grad()
def forward_global(model: nn.Module, x: np.ndarray, batch: int = 4096, input_policy: str = 'canonical_float32') -> np.ndarray:
    """Fixed-batch-padded forward pass matching the campaign checkpoint inference exactly."""
    x = np.asarray(x, np.float32)
    device = next(model.parameters()).device
    outdim = next(v.shape[0] for k, v in reversed(list(model.state_dict().items())) if k.endswith('weight') and v.ndim == 2)
    result = np.empty((len(x), outdim), np.float32)
    for start in range(0, len(x), batch):
        a = np.array(x[start:start + batch], copy=True)
        if input_policy == 'canonical_float16_roundtrip':
            a = a.astype(np.float16).astype(np.float32)
        elif input_policy != 'canonical_float32':
            raise ValueError(input_policy)
        buf = torch.zeros((batch, x.shape[1]), device=device, dtype=torch.float32)
        buf[:len(a)] = torch.as_tensor(a, device=device)
        result[start:start + len(a)] = model(buf)[:len(a)].cpu().numpy()
    return result
