"""M2 R3 three identically initialized34-input heads; membership is frozen."""
import math
import torch
from torch import nn
from .m2_components_v1 import objective, optimizer, learning_rate


class Head(nn.Module):
    def __init__(self):
        super().__init__()
        self.core = nn.Sequential(nn.Linear(34, 128), nn.SiLU(), nn.Linear(128, 128),
                                  nn.SiLU(), nn.Linear(128, 2))
        self.tokens = nn.Parameter(torch.empty((2, 16, 8), dtype=torch.float32))
        generator = torch.Generator(device='cpu').manual_seed(42)
        with torch.no_grad():
            for layer in self.core:
                if isinstance(layer, nn.Linear):
                    nn.init.kaiming_uniform_(layer.weight, a=math.sqrt(5), generator=generator)
                    layer.bias.uniform_(-1 / math.sqrt(layer.in_features),
                                        1 / math.sqrt(layer.in_features), generator=generator)
            self.core[-1].weight.zero_()
            self.core[-1].bias.zero_()
            self.tokens.normal_(0, .02, generator=generator)

    def forward(self, h, yhat, root, view, sigma):
        # Inputs and eligible view IDs are authenticated by the event/serving boundary.
        first = torch.div(view, 16, rounding_mode='floor')
        second = torch.remainder(view, 16)
        context = torch.cat((self.tokens[0, first], self.tokens[1, second]), dim=1)
        residual = self.core(torch.cat((yhat, h, context), dim=1))
        scaled = sigma * residual
        return root + scaled
