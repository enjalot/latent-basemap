"""Prospectively fixed P3 field derivative decomposition and trunk sensitivity."""
import torch
from . import p3_stable_field_v1 as fast


def direct_path(warm, locations, delta, weights, steps):
    state = warm
    path = {0: state}
    for index in range(6):
        weight = weights[index//2]
        m = weight.shape[1]
        displacement = state[:, None, :] - locations[None, :m, :]
        radius = torch.sqrt((displacement*displacement).sum(-1) + state.new_tensor(.05)**2)
        weighted = (weight[:, :, None]*(locations[None, :m, :] + (delta[:, :m]/radius)[:, :, None]*displacement)).sum(1)
        state = (1-steps[index])*state + steps[index]*.5*(warm+weighted)
        if index in (1, 3, 5):
            path[index+1] = state
    return state, path


def errors(actual, expected, rtol=1e-4, atol=2e-6):
    difference = (actual-expected).abs()
    allowed = atol+rtol*expected.abs()
    return dict(passed=bool(torch.isfinite(actual).all() and torch.isfinite(expected).all() and (difference <= allowed).all()),
        maximum_absolute=float(difference.max()), rms=float(difference.double().square().mean().sqrt()),
        maximum_tolerance_ratio=float((difference/allowed).max()), failed_elements=int((difference > allowed).sum()), rtol=rtol, atol=atol)


def field_decomposition(model, x, distances):
    with torch.no_grad(), fast.batch_checks():
        _, details = model(x, distances=distances)
        inputs = [details[k].detach() for k in ('warm', 'locations', 'delta')]
        inputs += [v.detach() for v in details['weights']]
        inputs += [details['steps'].detach()]
        fast.original._roundoff = []
        _, candidate, _ = fast.field_path(*inputs[:3], inputs[3:6], inputs[6])
        negative_count = sum(int(v) for v in fast.original._roundoff)
        fast.original._roundoff = None
        direct = {k: [] for k in (0, 2, 4, 6)}
        for first in range(0, len(x), 512):
            subset = [inputs[0][first:first+512], inputs[1], inputs[2][first:first+512]]
            subset += [v[first:first+512] for v in inputs[3:6]]
            _, path = direct_path(*subset[:3], subset[3:6], inputs[6])
            for k in direct:
                direct[k].append(path[k])
        forward = {}
        for k in direct:
            reference = torch.cat(direct[k])
            forward[str(k)] = dict(all=errors(candidate[k], reference), hidden=errors(candidate[k][:, :32], reference[:, :32]), display=errors(candidate[k][:, 32:], reference[:, 32:]))
    positions = torch.div(torch.arange(16, device=x.device)*(len(x)-1), 15, rounding_mode='floor') if len(x) >= 16 else torch.arange(len(x), device=x.device)
    selected = [inputs[0][positions], inputs[1], inputs[2][positions], *[v[positions] for v in inputs[3:6]], inputs[6]]
    gradients = {}
    for label in ('hidden', 'display'):
        cotangent = torch.zeros((len(positions), 35), device=x.device, dtype=torch.float64)
        if label == 'hidden':
            cotangent[:, :32] = torch.where(torch.arange(32, device=x.device)%2 == 0, 1., -1.)/32
        else:
            cotangent[:, 32:] = torch.tensor([1., -1., 1.], device=x.device, dtype=torch.float64)/3
        oracle_inputs = [v.double().clone().requires_grad_() for v in selected]
        oracle, oracle_path = direct_path(*oracle_inputs[:3], oracle_inputs[3:6], oracle_inputs[6])
        oracle_grad = torch.autograd.grad((oracle*cotangent).sum(), oracle_inputs)
        gradients[label] = {}
        for dtype in (torch.float64, torch.float32):
            leaves = [v.to(dtype=dtype).clone().requires_grad_() for v in selected]
            with fast.batch_checks():
                actual, path, _ = fast.field_path(*leaves[:3], leaves[3:6], leaves[6])
                native_grad = torch.autograd.grad((actual*cotangent.to(dtype)).sum(), leaves)
            rtol, atol = (5e-11, 3e-12) if dtype == torch.float64 else (1e-4, 2e-6)
            checks = {f'path{k}': errors(v, oracle_path[k].detach().to(dtype), rtol, atol) for k, v in path.items()}
            for index, (got, want) in enumerate(zip(native_grad, oracle_grad)):
                want = want.to(dtype)
                if 3 <= index <= 5:
                    got = got-got.mean(1, keepdim=True)
                    want = want-want.mean(1, keepdim=True)
                checks[['warm35', 'locations', 'delta', 'weights16', 'weights64', 'weights128', 'eta6'][index]] = errors(got, want, rtol, atol)
            gradients[label][str(dtype)] = checks
    passed = all(v['all']['passed'] for v in forward.values()) and all(v['passed'] for group in gradients.values() for precision in group.values() for v in precision.values())
    return dict(passed=passed, full_pack_rows=len(x), forward=forward, negative_squared_roundoff_clamped=negative_count,
        vjp_sorted_unique_positions=positions.cpu().tolist(), vjp=gradients,
        scope='Identical captured warm/source/locations/steps; direct finite displacement recurrence with unmodified rounded weights, no renormalization. Weight derivatives on simplex tangent.')


def trunk_sensitivity(model, x):
    layers = {'proj_in': model.common.trunk.proj_in, 'down': model.common.trunk.down[0],
              'block0': model.common.trunk.blocks[0][0], 'block1': model.common.trunk.blocks[1][0]}
    def capture(tile):
        records = {k: [] for k in layers}
        hooks = [module.register_forward_hook(lambda m, args, output, key=k: records[key].append(output.detach())) for k, module in layers.items()]
        try:
            with torch.no_grad():
                values = [fast.radial_conversion(model.common.trunk(x[first:first+tile]), 8.) for first in range(0, len(x), tile)]
            return {k: torch.cat(v) for k, v in records.items()}, torch.cat(values)
        finally:
            for hook in hooks:
                hook.remove()
    baseline, warm = capture(len(x))
    results = {}
    for tile in (512, 256):
        reference, reference_warm = capture(tile)
        entries = {}
        for key, value in baseline.items():
            other = reference[key]
            changed = (value > 0) != (other > 0)
            margins = torch.stack((value[changed].abs(), other[changed].abs()))
            entries[key] = dict(elements=value.numel(), positive=int((value > 0).sum()), zero=int((value == 0).sum()), negative=int((value < 0).sum()),
                reference_positive=int((other > 0).sum()), reference_zero=int((other == 0).sum()), reference_negative=int((other < 0).sum()),
                changed_relu_branches=int(changed.sum()), changed_sign_classifications=int((torch.sign(value) != torch.sign(other)).sum()),
                changed_margin_max=None if margins.numel() == 0 else float(margins.max()),
                changed_margin_mean=None if margins.numel() == 0 else float(margins.double().mean()))
        results[str(tile)] = dict(layers=entries, warm=errors(warm, reference_warm), up_activation='SiLU, smooth; no ReLU branch classification')
        del reference
    return results
