"""Insert a trainable identity/ReLU stage after the native model's nonnegative up output."""
import torch
from torch import nn
from torch.nn import functional as F


class IdentityReadout(nn.Module):
    def __init__(self,original):
        super().__init__()
        assert isinstance(original,nn.Linear)
        self.out_features=original.out_features
        # Construct on CPU and restore its RNG; transferring an identity consumes no CUDA RNG.
        with torch.random.fork_rng(devices=[]):
            self.adapter=nn.Linear(original.in_features,original.in_features,
                                   device='cpu',dtype=original.weight.dtype)
            with torch.no_grad():
                self.adapter.weight.copy_(torch.eye(original.in_features,dtype=original.weight.dtype))
                self.adapter.bias.zero_()
        self.adapter.to(original.weight.device)
        self.original=original

    def forward(self,x):
        return self.original(F.relu(self.adapter(x)))


def deepen(model):
    assert isinstance(model.proj_out,nn.Linear)
    old=list(model.parameters())
    model.proj_out=IdentityReadout(model.proj_out)
    extra=list(model.proj_out.adapter.parameters())
    assert len(extra)==2
    assert [id(p) for p in model.parameters() if id(p) not in {id(v) for v in extra}]==[id(p) for p in old]
    return old,extra
