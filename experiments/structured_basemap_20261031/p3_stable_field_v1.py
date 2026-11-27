"""Prospective single P3 stability candidate: FP64 finite-field core, FP32 boundaries."""
import copy
import torch
from . import p3_algebraic_v2 as original
from .p3_algebraic_v2 import *


def field_step(state, warm, locations, delta, weight, eta):
    dtype = state.dtype
    return original.field_step(state.double(), warm.double(), locations.double(), delta.double(), weight.double(), eta.double()).to(dtype)


def field_path(warm, locations, delta, weights, steps, *, intervention='ordinary', energies=False):
    dtype = warm.dtype
    result, path, energy = original.field_path(warm.double(), locations.double(), delta.double(),
        [v.double() for v in weights], steps.double(), intervention=intervention, energies=energies)
    return result.to(dtype), {k: v.to(dtype) for k, v in path.items()}, energy


class LearnedField(original.LearnedField):
    def forward(self, x, *, distances=None, intervention='ordinary', energies=False):
        loc, beta, steps = self.effective()
        warm, delta, weights = self.common(x, beta, distances=distances)
        state, path, energy = field_path(warm, loc, delta, weights, steps, intervention=intervention, energies=energies)
        return state, dict(path=path, energies=energy, warm=warm, delta=delta, weights=weights, locations=loc, beta=beta, steps=steps)

    def export_effective(self):
        return EffectiveField(copy.deepcopy(self.common), *self.effective())


class EffectiveField(original.EffectiveField):
    def forward(self, x, *, distances=None, intervention='ordinary', energies=False):
        warm, delta, weights = self.common(x, self.beta, distances=distances)
        state, path, energy = field_path(warm, self.locations, delta, weights, self.steps, intervention=intervention, energies=energies)
        return state, dict(path=path, energies=energy, warm=warm, delta=delta, weights=weights,
            locations=self.locations, beta=self.beta, steps=self.steps)


def initial_pair(prototypes, temperatures):
    field, static = original.initial_pair(prototypes, temperatures)
    result = LearnedField(field.common, field.raw_locations)
    result.load_state_dict(field.state_dict())
    return result, static
