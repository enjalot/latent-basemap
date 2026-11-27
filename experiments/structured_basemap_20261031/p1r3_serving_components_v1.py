"""Saved R3 prefix inference, including a genuinely compiled Hadd state."""
import torch
from torch import nn
from torch.nn import functional as F


class CompiledHadd(nn.Module):
    """Store C=B@U once, with the registered FP64 product and FP32 export."""
    def __init__(self, original=None):
        super().__init__()
        self.first = nn.Linear(64, 64)
        self.V = nn.Parameter(torch.zeros(30, 16, 128) if original is None else original.V.detach().clone())
        self.bias = nn.Parameter(torch.zeros(30, 16) if original is None else original.bias.detach().clone())
        self.C = nn.Parameter(torch.zeros(30, 3, 16) if original is None else
                              (original.B.detach().double()[None] @ original.U.detach().double()).float())
        if original is not None:
            self.first.load_state_dict(original.first.state_dict())
        self.requires_grad_(False)

    def forward(self, t, root, path):
        features = torch.cat((F.silu(self.first(t)), t), dim=1)
        effect = torch.zeros((len(t), 4, 3), device=t.device, dtype=t.dtype)
        for node in range(1, 31):
            found = (path == node).nonzero(as_tuple=False)
            rows, depth = found[:, 0], found[:, 1]
            hidden = F.silu(F.linear(features, self.V[node - 1], self.bias[node - 1]))
            value = F.linear(hidden, self.C[node - 1])
            effect[rows, depth] = value[rows]
        cumulative = effect[:, 0]
        result = []
        for depth in range(4):
            if depth:
                cumulative = cumulative + effect[:, depth]
            result.append(root + cumulative)
        return torch.stack(result, dim=1)


def route_block(encoder, router, t):
    z = encoder(t)
    soft, prefixes, logits = router(z)
    path, hard_logits = router.hard(z)
    if not torch.equal(logits, hard_logits):
        raise AssertionError('Soft and hard route logits differ')
    return dict(code=z, soft=soft, logits=logits, path=path)


def padded(values, width, torch_device='cuda:0'):
    result = torch.zeros((4096, width), device=torch_device, dtype=torch.float32)
    result[:len(values)] = torch.as_tensor(values, device=torch_device)
    return result
