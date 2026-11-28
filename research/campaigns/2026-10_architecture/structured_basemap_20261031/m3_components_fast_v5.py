"""Prospective fixed CUDA shapes for both compiled M3 paths."""
import copy
import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable
from . import m3_components_fast_v3 as base
from . import m3_components_fast_v4 as previous
finite = base.finite
batch_checks = base.batch_checks
topology = base.topology
objective = base.objective
optimizer = base.optimizer
learning_rate = base.learning_rate
strict_determinism = base.strict_determinism
dense_pairs = base.dense_pairs
upper_pairs = base.upper_pairs
Common = base.Common
AttentionMixer = previous.AttentionMixer
_static_fwd = _static_bwd = None


def operator_steps_for(device):
    if device.type != 'cuda':
        return base.compiled_steps()
    global _static_fwd, _static_bwd
    strict_determinism()
    if _static_fwd is None:
        _static_fwd = torch.compile(base._fwd_step, dynamic=False)
        _static_bwd = torch.compile(base._bwd_step, dynamic=False)
    return _static_fwd, _static_bwd


class FiniteOperator(torch.autograd.Function):

    @staticmethod
    def forward(ctx, forcing, g, left, right, incidence, steps):
        if forcing.ndim != 3 or forcing.shape[1:] != (32, 16) or forcing.dtype not in (torch.float32, torch.float64):
            raise ValueError('Private32x16 field required')
        if g.shape != (len(forcing), 496) or g.dtype != forcing.dtype or incidence.dtype != forcing.dtype:
            raise ValueError('Compatible per-point gates required')
        if type(steps) is not int or not 0 <= steps <= 64:
            raise ValueError('Fixed finite diagnostic step count required')
        if not bool(torch.isfinite(forcing).all() & torch.isfinite(g).all()):
            raise FloatingPointError('Nonfinite M3 operator input')
        if bool(((g < 0.05) | (g > 1.0)).any()):
            raise ValueError('Conductance outside the registered finite range')
        fwd, _ = operator_steps_for(forcing.device)
        with torch.autocast(device_type=forcing.device.type, enabled=False):
            G = dense_pairs(g, left, right) / 48.0
            states = torch.empty((steps + 1, *forcing.shape), dtype=forcing.dtype, device=forcing.device)
            states[0] = forcing
            for step in range(steps):
                states[step + 1] = fwd(states[step], forcing, G)
        ctx.save_for_backward(states, G, left, right)
        ctx.steps = steps
        return states[-1].clone()

    @staticmethod
    @once_differentiable
    def backward(ctx, incoming):
        states, G, left, right = ctx.saved_tensors
        _, bwd = operator_steps_for(incoming.device)
        with torch.autocast(device_type=incoming.device.type, enabled=False):
            a = incoming.contiguous()
            df = torch.zeros_like(a)
            DG = torch.zeros_like(G)
            for step in range(ctx.steps - 1, -1, -1):
                a, df, DG = bwd(states[step], a, G, df, DG)
            force_grad = df + a
            gate_grad = upper_pairs(DG, left, right) / 48.0
        if not bool(torch.isfinite(force_grad).all() & torch.isfinite(gate_grad).all()):
            raise FloatingPointError('Nonfinite M3 operator gradient')
        return (force_grad, gate_grad, None, None, None, None)


class PrivateMemoryMap(previous.PrivateMemoryMap):
    def forward(self, x, *, trunk_amp=False, operator_steps=6, return_internal=False):
        strict_determinism()
        n = len(x)
        padded = self.kind in ('O6', 'A2') and x.device.type == 'cuda' and (trunk_amp or self.force_training_shape)
        if padded:
            if not 0 < n <= 32768: raise ValueError('Fixed training input requires1..32768 unique rows')
            if n < 32768: x = torch.cat((x, x[-1:].expand(32768-n, -1)))
        forcing, q, v = self.common.features(x, trunk_amp=trunk_amp)
        with torch.autocast(device_type=x.device.type, enabled=False):
            g = self.common.gates(q, self.left, self.right)
            if self.kind == 'O6':
                z = FiniteOperator.apply(forcing, g, self.left, self.right, self.incidence, operator_steps)
            elif self.kind == 'A2':
                if operator_steps != 6: raise ValueError('Step interventions apply only to O6')
                z = self.mixer(forcing, g, self.left, self.right)
            else:
                if operator_steps != 6: raise ValueError('Step interventions apply only to O6')
                z = self.mixer(forcing, g)
            joined = torch.cat((z.flatten(1), q, v), dim=1)
            hidden = F.silu(finite(self.common.decoder[0](joined), 'decoder hidden'))
            coordinates = finite(self.common.decoder[2](hidden), '3D coordinates')
        if return_internal:
            internal = dict(forcing=forcing, query=q, bypass=v, gates=g, final=z)
            if padded: return coordinates[:n], {k: value[:n] for k, value in internal.items()}
            return coordinates, internal
        return coordinates[:n] if padded else coordinates



def matched_models():
    models = {name: PrivateMemoryMap(name) for name in ('O6', 'A2', 'M256')}
    for name in ('A2', 'M256'):
        models[name].common = copy.deepcopy(models['O6'].common)
    return models
