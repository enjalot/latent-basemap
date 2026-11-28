"""P2 R1 fresh A/B: one dynamic slot mixer versus the full-interface MLP."""
import copy, hashlib, math
from contextlib import contextmanager
import torch
from torch import nn
from torch.nn import functional as F

_pending = None


def finite(x, label):
    valid = torch.isfinite(x).all()
    if _pending is None:
        if not bool(valid): raise FloatingPointError('P2 R1 nonfinite ' + label)
    else: _pending.append((valid.detach(), label))
    return x


@contextmanager
def batch_checks():
    global _pending
    if _pending is not None: raise RuntimeError('Nested P2 R1 checks')
    _pending = []
    try:
        yield
        if _pending and not bool(torch.stack([v for v, _ in _pending]).all()):
            raise FloatingPointError('P2 R1 nonfinite: ' + ', '.join(k for v, k in _pending if not bool(v)))
    finally: _pending = None


def generator(tag):
    message = b'P2-R1-initializer-v1\0' + (2026103001).to_bytes(8, 'little') + tag.encode()
    return torch.Generator(device='cpu').manual_seed(int.from_bytes(hashlib.sha256(message).digest()[:8], 'little') & ((1 << 63) - 1))


def initialize(module, prefix):
    with torch.no_grad():
        for name, layer in module.named_modules():
            if isinstance(layer, nn.Linear):
                nn.init.xavier_uniform_(layer.weight, generator=generator(prefix + '/' + name + '/weight'))
                if layer.bias is not None: layer.bias.zero_()
            elif isinstance(layer, nn.LayerNorm): layer.weight.fill_(1); layer.bias.zero_()


def attention(q, k, v):
    n, slots, _ = q.shape
    q = q.reshape(n, slots, 2, 32).transpose(1, 2)
    k = k.reshape(n, -1, 2, 32).transpose(1, 2)
    v = v.reshape(n, -1, 2, 32).transpose(1, 2)
    logits = finite((q @ k.transpose(-1, -2)) / math.sqrt(32), 'attention logits')
    weights = torch.softmax(logits - logits.amax(dim=-1, keepdim=True), dim=-1)
    return finite((weights @ v).transpose(1, 2).reshape(n, slots, 64), 'attention result')


class CrossRead(nn.Module):
    def __init__(self):
        super().__init__()
        self.query_norm = nn.LayerNorm(64, eps=1e-5); self.bank_norm = nn.LayerNorm(64, eps=1e-5)
        self.query = nn.Linear(64, 64); self.key = nn.Linear(64, 64)
        self.value = nn.Linear(64, 64); self.output = nn.Linear(64, 64)
        self.ffn_norm = nn.LayerNorm(64, eps=1e-5)
        self.ffn = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64))

    def forward(self, slots, tokens):
        normalized = self.bank_norm(tokens)
        z = slots + self.output(attention(self.query(self.query_norm(slots)), self.key(normalized), self.value(normalized)))
        return finite(z + self.ffn(self.ffn_norm(z)), 'cross residual')


class SlotAttention(nn.Module):
    def __init__(self):
        super().__init__()
        self.attention_norm = nn.LayerNorm(64, eps=1e-5)
        self.query = nn.Linear(64, 64); self.key = nn.Linear(64, 64)
        self.value = nn.Linear(64, 64); self.output = nn.Linear(64, 64)
        self.ffn_norm = nn.LayerNorm(64, eps=1e-5)
        self.ffn = nn.Sequential(nn.Linear(64, 128), nn.SiLU(), nn.Linear(128, 64))

    def forward(self, z):
        value = self.attention_norm(z)
        h = z + self.output(attention(self.query(value), self.key(value), self.value(value)))
        return finite(h + self.ffn(self.ffn_norm(h)), 'SAB residual')


class FullInterfaceMLP(nn.Module):
    def __init__(self):
        super().__init__()
        self.norm = nn.LayerNorm(64, eps=1e-5)
        self.net = nn.Sequential(nn.Linear(512, 32), nn.SiLU(), nn.Linear(32, 512))

    def forward(self, z):
        return finite(z + self.net(self.norm(z).flatten(1)).reshape(-1, 8, 64), 'MLP residual')


class Root(nn.Module):
    def __init__(self, kind):
        super().__init__()
        if kind not in ('A', 'B'): raise ValueError('Mandatory R1 A/B only')
        self.kind = kind
        self.input = nn.Linear(768, 256)
        self.residuals = nn.ModuleList([nn.Linear(256, 256) for _ in range(2)])
        self.to_code = nn.Linear(256, 32); self.direct = nn.Linear(768, 32)
        self.anchors = nn.Parameter(torch.zeros(64, 32))
        self.labels = nn.Parameter(torch.empty(64, 16)); self.slots = nn.Parameter(torch.empty(8, 64))
        self.tokens = nn.Sequential(nn.Linear(81, 64), nn.SiLU(), nn.Linear(64, 64), nn.SiLU())
        self.cross = CrossRead()
        self.mixer = SlotAttention() if kind == 'A' else FullInterfaceMLP()
        self.code = nn.Linear(512, 32)
        self.overview = nn.Sequential(nn.Linear(32, 128), nn.SiLU(), nn.Linear(128, 3))
        initialize(self, 'common')
        initialize(self.mixer, 'specific/' + kind + '/mixer')
        with torch.no_grad():
            self.labels.normal_(0, .02, generator=generator('common/labels'))
            self.slots.normal_(0, .02, generator=generator('common/slots'))

    def initial_code(self, x):
        h = F.silu(self.input(x))
        for layer in self.residuals: h = h + F.silu(layer(h))
        return finite(self.to_code(h) + self.direct(x), 'u0')

    def forward(self, x):
        if x.dtype != torch.float32 or x.ndim != 2 or x.shape[1] != 768: raise ValueError('Canonical FP32 input required')
        finite(x, 'input'); u = self.initial_code(x)
        delta = u[:, None, :] - self.anchors[None, :, :]
        square = delta.square()
        relation = torch.cat((delta, square, square.sum(dim=-1, keepdim=True), self.labels[None].expand(len(x), -1, -1)), dim=-1)
        tokens = finite(self.tokens(relation), 'tokens')
        z = self.cross(self.slots[None].expand(len(x), -1, -1), tokens)
        mixed = self.mixer(z)
        code = finite(self.code(mixed.flatten(1)), 'code')
        y = finite(self.overview(code), 'overview')
        return y, code, u, z


def root_pair(anchor_inputs):
    if anchor_inputs.shape != (64, 768) or anchor_inputs.dtype != torch.float32 or anchor_inputs.device.type != 'cpu':
        raise ValueError('Frozen CPU FP32 64-anchor canonical initialization inputs required')
    a, b = Root('A'), Root('B')
    with torch.no_grad(), batch_checks(): a.anchors.copy_(a.initial_code(anchor_inputs))
    state = a.state_dict(); common = {k: v for k, v in state.items() if not k.startswith('mixer.')}
    b.load_state_dict(common, strict=False)
    if sum(p.numel() for p in a.parameters()) != 462371 or sum(p.numel() for p in b.parameters()) != 462339:
        raise AssertionError('Original R1 parameter counts changed')
    return a, b


# R1 and R2 share the explicitly stated FP32 BCE and optimizer/schedule recipe.
from .p2_components_v1 import optimizer, learning_rate, event_losses
