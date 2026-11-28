"""Owner-derived M3 finite numerical successor, without reference-class mutation.

Centered Gram/clamp, deterministic split-K, null key-bias removal and compiled operations form a new
finite numerical identity. Same-state value/VJP qualification is required.
"""
import copy
import math
import torch
from torch.nn import functional as F
from torch.autograd.function import once_differentiable
from . import m3_components_batched_v1 as M
finite = M.finite
batch_checks = M.batch_checks
topology = M.topology
objective = M.objective
optimizer = M.optimizer
learning_rate = M.learning_rate
_maps = {}
_cfwd = _cbwd = _cblock2 = None


def pair_maps(left, right):
    key = (left.device, left.data_ptr())
    if key not in _maps:
        to_dense = torch.full((32, 32), 496, dtype=torch.int64)
        to_dense[left.cpu(), right.cpu()] = torch.arange(496)
        to_dense[right.cpu(), left.cpu()] = torch.arange(496)
        upper = left.cpu() * 32 + right.cpu()
        _maps[key] = (to_dense.flatten().to(left.device), upper.to(left.device))
    return _maps[key]

def upper_pairs(matrix, left, right):
    _, upper = pair_maps(left, right)
    return matrix.flatten(1).index_select(1, upper)

class SplitLinearFn(torch.autograd.Function):

    @staticmethod
    def forward(ctx, x, weight, bias):
        ctx.save_for_backward(x, weight)
        return torch.nn.functional.linear(x, weight, bias)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        x, weight = ctx.saved_tensors
        xs, gs = (x.reshape(-1, x.shape[-1]), grad.reshape(-1, grad.shape[-1]))
        n = len(xs)
        chunk = 2048
        main = n - n % chunk
        if main:
            gw = (gs[:main].view(main // chunk, chunk, gs.shape[1]).transpose(1, 2) @ xs[:main].view(main // chunk, chunk, xs.shape[1])).sum(0)
        else:
            gw = weight.new_zeros(weight.shape)
        if main < n:
            gw = gw + gs[main:].T @ xs[main:]
        return (grad @ weight, gw, gs.sum(0))

class DensePairs(torch.autograd.Function):
    """dense_pairs with a deterministic backward: each edge value appears at (i,j) and (j,i), so its gradient is
    upper(grad + grad^T); the diagonal fill has no gradient. No atomics."""

    @staticmethod
    def forward(ctx, values, left, right, fill):
        ctx.save_for_backward(left, right)
        to_dense, _ = pair_maps(left, right)
        padded = torch.cat((values, values.new_full((len(values), 1), fill)), 1)
        return padded.index_select(1, to_dense).view(len(values), 32, 32)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        left, right = ctx.saved_tensors
        return (upper_pairs(grad + grad.transpose(1, 2), left, right), None, None, None)

def dense_pairs(values, left, right, fill=0.0):
    return DensePairs.apply(values, left, right, fill)

class UpperPairs(torch.autograd.Function):

    @staticmethod
    def forward(ctx, matrix, left, right):
        ctx.save_for_backward(left, right)
        return upper_pairs(matrix, left, right)

    @staticmethod
    @once_differentiable
    def backward(ctx, grad):
        left, right = ctx.saved_tensors
        return (_upper_to_dense(grad, left, right), None, None)

def _upper_to_dense(grad, left, right):
    out = grad.new_zeros((len(grad), 32 * 32))
    _, upper = pair_maps(left, right)
    out[:, upper] = grad
    return out.view(len(grad), 32, 32)

def _fwd_step(z, forcing, G):
    zc = z - z.mean(1, keepdim=True)
    n = (zc * zc).sum(-1)
    sq = (n[:, :, None] + n[:, None, :] - 2 * (zc @ zc.transpose(1, 2))).clamp_min(0)
    C = G * torch.rsqrt(1 + sq / 4.0)
    return (2 * z + forcing) / 3.0 - (C.sum(-1, keepdim=True) * z - C @ z)

def _bwd_step(s, a, G, df, DG):
    sc = s - s.mean(1, keepdim=True)
    n = (sc * sc).sum(-1)
    sq = (n[:, :, None] + n[:, None, :] - 2 * (sc @ sc.transpose(1, 2))).clamp_min(0)
    R = torch.rsqrt(1 + sq / 4.0)
    Mx = s @ a.transpose(1, 2)
    d = torch.diagonal(Mx, dim1=1, dim2=2)
    cross = d[:, :, None] + d[:, None, :] - Mx - Mx.transpose(1, 2)
    C = G * R
    E = G * R.pow(3) * cross / 4.0
    a_next = 2.0 * a / 3.0 - (C.sum(-1, keepdim=True) * a - C @ a) + (E.sum(-1, keepdim=True) * s - E @ s)
    return (a_next, df + a / 3.0, DG - R * cross)

def _ln(z, w, b):
    c = z - z.mean(dim=-1, keepdim=True)
    return c * torch.rsqrt(c.square().mean(dim=-1, keepdim=True) + 1e-05) * w + b

def _block_split(z, gate_logs, p):
    # Shared key bias adds a row constant to attention logits. Remove that
    # exact null direction before finite softmax arithmetic; keep its state
    # and explicit zero task-loss derivative. All other biases stay active.
    lin = lambda x, n: SplitLinearFn.apply(x, p[n + '.weight'],
        p[n + '.bias'] * 0 if n == 'k' else p[n + '.bias'])
    norm = _ln(z, p['ln1.weight'], p['ln1.bias'])
    B = len(z)
    q, k, v = (lin(norm, n).reshape(B, 32, 2, 8).transpose(1, 2) for n in ('q', 'k', 'v'))
    logits = q @ k.transpose(-2, -1) / math.sqrt(8) + gate_logs[:, None]
    e = torch.exp(logits - logits.amax(dim=-1, keepdim=True))
    mixed = (e / e.sum(dim=-1, keepdim=True) @ v).transpose(1, 2).reshape(B, 32, 16)
    y = z + lin(mixed, 'out')
    return y + lin(F.silu(lin(_ln(y, p['ln2.weight'], p['ln2.bias']), 'ffn_in')), 'ffn_out')

def fast_gates(self, q, left, right):
    """upper_pairs is an index_select with unique indices; give it a scatter-free backward too."""
    key_norm = M.finite(torch.linalg.vector_norm(self.raw_keys, dim=1, keepdim=True), 'key norm')
    keys = M.finite(self.raw_keys / key_norm.clamp_min(1e-06), 'normalized keys')
    a = torch.tanh(M.finite(torch.matmul(q, keys.T), 'key response'))
    theta = 2 * torch.tanh(M.finite(self.raw_edges, 'raw edge biases'))
    logits = M.finite(theta + UpperPairs.apply(a[:, :, None] * a[:, None, :], left, right), 'conductance logits')
    return M.finite(0.05 + 0.95 * torch.sigmoid(logits), 'conductance')

def _slot3_backward(ctx, incoming):
    states, G, left, right = ctx.saved_tensors
    _, bwd = compiled_steps()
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

def strict_determinism():
    if not torch.are_deterministic_algorithms_enabled() or torch.is_deterministic_algorithms_warn_only_enabled():
        raise RuntimeError('M3 compiled successor requires strict deterministic algorithms')


def compiled_steps():
    global _cfwd, _cbwd
    strict_determinism()
    if _cfwd is None:
        _cfwd = torch.compile(_fwd_step, dynamic=True)
        _cbwd = torch.compile(_bwd_step, dynamic=True)
    return _cfwd, _cbwd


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
        fwd, _ = compiled_steps()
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
        _, bwd = compiled_steps()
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

class Common(M.Common):
    gates = fast_gates


class AttentionMixer(M.AttentionMixer):
    def forward(self, forcing, g, left, right):
        global _cblock2
        strict_determinism()
        if _cblock2 is None:
            _cblock2 = torch.compile(_block_split, dynamic=True)
        gate_logs = dense_pairs(torch.log(g), left, right, 0.)
        z = forcing
        for block in self.blocks:
            z = _cblock2(z, gate_logs, dict(block.named_parameters()))
        return finite(z, 'attention mixer output')


class PrivateMemoryMap(torch.nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ('O6', 'A2', 'M256'):
            raise ValueError('One of the three mandatory M3 architectures required')
        self.kind = kind
        self.common = Common()
        if kind == 'A2': self.mixer = AttentionMixer()
        elif kind == 'M256': self.mixer = M.StaticMixer()
        left, right, incidence = topology()
        for name, value in dict(left=left, right=right, incidence=incidence).items():
            self.register_buffer(name, value)

    def forward(self, x, *, trunk_amp=False, operator_steps=6, return_internal=False):
        strict_determinism()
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
            return coordinates, dict(forcing=forcing, query=q, bypass=v, gates=g, final=z)
        return coordinates


def matched_models():
    models = {name: PrivateMemoryMap(name) for name in ('O6', 'A2', 'M256')}
    for name in ('A2', 'M256'):
        models[name].common = copy.deepcopy(models['O6'].common)
    return models

