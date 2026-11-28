"""Prospective A2 fixed training-shape successor; native/restart gates required."""
import copy
import torch
from . import m3_components_fast_v3 as base
finite = base.finite
batch_checks = base.batch_checks
topology = base.topology
objective = base.objective
optimizer = base.optimizer
learning_rate = base.learning_rate
FiniteOperator = base.FiniteOperator
Common = base.Common
_static_cblock2 = None


class AttentionMixer(base.AttentionMixer):
    def forward(self, forcing, g, left, right):
        # CPU arithmetic is exactly the existing qualified CPU branch.
        if forcing.device.type != 'cuda':
            return super().forward(forcing, g, left, right)
        global _static_cblock2
        base.strict_determinism()
        if _static_cblock2 is None:
            _static_cblock2 = torch.compile(base._block_split, dynamic=False)
        gate_logs = base.dense_pairs(torch.log(g), left, right, 0.)
        z = forcing
        for block in self.blocks:
            z = _static_cblock2(z, gate_logs, dict(block.named_parameters()))
        return finite(z, 'attention mixer output')


class PrivateMemoryMap(base.PrivateMemoryMap):
    def __init__(self, kind):
        super().__init__(kind)
        if kind == 'A2':
            # Preserve initialization draws, values, ordering and parameter names.
            self.mixer.__class__ = AttentionMixer
        self.force_training_shape = False

    def forward(self, x, *, trunk_amp=False, operator_steps=6, return_internal=False):
        n = len(x)
        padded = self.kind == 'A2' and x.device.type == 'cuda' and (trunk_amp or self.force_training_shape)
        if padded:
            if not 0 < n <= 32768:
                raise ValueError('A2 fixed training input requires 1..32768 unique rows')
            if n < 32768:
                x = torch.cat((x, x[-1:].expand(32768-n, -1)))
        result = super().forward(x, trunk_amp=trunk_amp, operator_steps=operator_steps, return_internal=return_internal)
        if not padded:
            return result
        if return_internal:
            coordinates, internal = result
            return coordinates[:n], {key: value[:n] for key, value in internal.items()}
        return result[:n]


def matched_models():
    models = {name: PrivateMemoryMap(name) for name in ('O6', 'A2', 'M256')}
    for name in ('A2', 'M256'):
        models[name].common = copy.deepcopy(models['O6'].common)
    return models
