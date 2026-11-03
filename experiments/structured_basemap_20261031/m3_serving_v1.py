"""Fixed4096 padded M3 canonical placement for the reviewed fixed compiled-shape identity."""
import numpy as np
import torch
from . import m3_components_fast_v5 as components
from .durable_common import checked

IDENTITY = 'M3-R2-slot-Laplacian-split-K-keybias-fixedCompiledShapes-FP32-v4'
UNCHANGED_A2_M256_COST_IDENTITY = 'M3-R2-slot-Laplacian-split-K-keybias-fixedA2shape-FP32-v3'


def load(binding, arm, device='cuda:0'):
    saved = torch.load(checked(binding), map_location='cpu', weights_only=False)
    allowed = {IDENTITY}
    if arm in ('A2', 'M256') and saved.get('cost_only') is True:
        allowed.add(UNCHANGED_A2_M256_COST_IDENTITY)
    if saved.get('numerical_identity') not in allowed:
        raise ValueError('Different finite numerical identity')
    model = components.PrivateMemoryMap(arm).to(device)
    model.load_state_dict(saved['model'], strict=True)
    model.eval()
    return model


def project(model, reader):
    if reader.shape != (len(reader), 768):
        raise ValueError('Canonical768 source required')
    result = np.empty((len(reader), 3), np.float32)
    device = next(model.parameters()).device
    if model.training: raise ValueError('Evaluation state required')
    with torch.no_grad():
        for first in range(0, len(reader), 4096):
            last = min(first+4096, len(reader))
            values = np.array(reader[np.arange(first,last)], np.float32, copy=True)
            if not np.isfinite(values).all(): raise ValueError('Nonfinite source input')
            x = torch.from_numpy(values).to(device)
            if len(x) < 4096: x = torch.cat((x, x[-1:].expand(4096-len(x), -1)))
            with components.batch_checks(): y = model(x, trunk_amp=False)
            result[first:last] = y[:last-first].cpu().numpy()
    if not np.isfinite(result).all(): raise FloatingPointError('Nonfinite emitted coordinates')
    return result
