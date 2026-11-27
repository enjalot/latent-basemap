"""Prospective same-input M3 value and derivative checks, training rows only."""
import copy
import gc
import math
import types
import numpy as np
import torch
from . import m3_components_batched_v1 as reference
from . import m3_components_fast_v5 as candidate
from .durable_common import checked


def features64(self, x, *, trunk_amp):
    if trunk_amp:
        raise ValueError('FP64 oracle is a same-input full-precision witness')
    rounded = x.to(torch.float16).to(torch.float64)
    h = self.trunk(rounded)
    return (torch.tanh(self.forcing(h)).reshape(-1, 32, 16),
            torch.tanh(self.query(h)), self.skip(rounded))


def norm_record(actual, expected, label):
    if actual is None or expected is None:
        return dict(passed=False, failure='Missing full-model derivative: '+label)
    actual, expected = actual.double(), expected.double()
    if not bool(torch.isfinite(actual).all() and torch.isfinite(expected).all()):
        return dict(passed=False, failure='Nonfinite full-model derivative: '+label, actual_nonfinite=int((~torch.isfinite(actual)).sum()), expected_nonfinite=int((~torch.isfinite(expected)).sum()))
    error = float(torch.linalg.vector_norm(actual - expected))
    norm = float(torch.linalg.vector_norm(expected))
    bound = 1e-4 * norm + 2e-6 * math.sqrt(expected.numel())
    return dict(error_l2=error, reference_l2=norm, absolute_plus_relative_bound=bound,
                elements=expected.numel(), passed=error <= bound)


def full_model_cases(source, device):
    """Every named tensor, including input VJP and near-zero key biases."""
    values = np.load(checked(source['canonical_input']), mmap_mode='r', allow_pickle=False)
    x = torch.from_numpy(np.array(values[:4096], copy=True)).to(device)
    values._mmap.close()
    cotangent = torch.randn((4096, 3), generator=torch.Generator().manual_seed(11),
                            dtype=torch.float64).to(device)
    records = {}
    for arm in ('O6', 'A2', 'M256'):
        state = torch.load(checked(source['initializers'][arm]), map_location='cpu',
                           weights_only=False)['model']

        def evaluate(module, dtype):
            model = module.PrivateMemoryMap(arm).to(device=device, dtype=dtype)
            model.load_state_dict(state)
            if module is candidate and arm in ('O6', 'A2'):
                model.force_training_shape = True
            if dtype == torch.float64:
                model.common.features = types.MethodType(features64, model.common)
            inp = x.to(dtype).detach().requires_grad_()
            with module.batch_checks():
                output = model(inp, trunk_amp=False)
                named = list(model.named_parameters())
                gradients = torch.autograd.grad((output.double() * cotangent).sum(),
                                                [inp] + [v for _, v in named], allow_unused=True)
            result = {'forward': output.detach().double(),
                      'input_vjp': None if gradients[0] is None else gradients[0].detach().double()}
            for (name, _), grad in zip(named, gradients[1:]):
                result['parameter:' + name] = None if grad is None else grad.detach().double()
            del model, inp, output, gradients
            return result

        oracle = evaluate(reference, torch.float64)
        arm_result = {}
        for name, module in (('reference32', reference), ('candidate32', candidate)):
            observed = evaluate(module, torch.float32)
            if observed.keys() != oracle.keys():
                raise AssertionError('Whole-model tensor roster changed')
            measurements = {key: norm_record(observed[key], oracle[key], arm + '/' + key)
                            for key in oracle}
            arm_result[name] = measurements
            # Caller persists every measurement, then enforces the unchanged all-tensor gate.
            del observed
        records[arm] = arm_result
        del state, oracle
        gc.collect()
        torch.cuda.empty_cache()
    return records


def detached_field_case(source, device):
    """Same captured FP32 forcing/gates; direct finite reference in FP64."""
    values = np.load(checked(source['canonical_input']), mmap_mode='r', allow_pickle=False)
    x = torch.from_numpy(np.array(values[:4096], copy=True)).to(device)
    values._mmap.close()
    model = reference.PrivateMemoryMap('O6').to(device)
    model.load_state_dict(torch.load(checked(source['initializers']['O6']), map_location=device,
                                    weights_only=False)['model'])
    with torch.no_grad(), reference.batch_checks():
        _, internals = model(x, return_internal=True)
    forcing, gates = internals['forcing'].double(), internals['gates'].double()
    incoming = torch.randn(forcing.shape, generator=torch.Generator().manual_seed(7),
                           dtype=torch.float64).to(device)

    def evaluate(operator, dtype):
        f, g = forcing.to(dtype).detach().requires_grad_(), gates.to(dtype).detach().requires_grad_()
        with reference.batch_checks():
            output = operator.apply(f, g, model.left, model.right, model.incidence.to(dtype), 6)
            df, dg = torch.autograd.grad((output * incoming.to(dtype)).sum(), (f, g))
        return [output.detach(), df.detach(), dg.detach()]

    oracle = evaluate(reference.FiniteOperator, torch.float64)
    records = {}
    for name, operator, dtype in (
        ('reference32', reference.FiniteOperator, torch.float32),
        ('candidate32', candidate.FiniteOperator, torch.float32),
        ('candidate64', candidate.FiniteOperator, torch.float64),
    ):
        actual = evaluate(operator, dtype)
        rtol, atol = (2e-11, 2e-12) if dtype == torch.float64 else (3e-5, 3e-7)
        comparisons = {}
        for label, got, expected in zip(('forward', 'forcing_vjp', 'gate_vjp'), actual, oracle):
            expected = expected.to(dtype)
            passed = bool(torch.isfinite(got).all() and torch.allclose(got, expected, rtol=rtol, atol=atol))
            comparisons[label] = dict(passed=passed, max_absolute_error=float((got - expected).abs().max()) if bool(torch.isfinite(got).all() and torch.isfinite(expected).all()) else None,
                                      rtol=rtol, atol=atol)
            # Caller persists the complete detached comparisons, then enforces candidate gates.
        records[name] = comparisons
    return records
