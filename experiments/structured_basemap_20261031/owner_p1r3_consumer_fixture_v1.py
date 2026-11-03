"""Small analytical checks for R3 inverse tails and a stored compiled head."""
from pathlib import Path
import math
import sys
import time
import traceback
from .durable_common import bind, read, write


def run(out):
    import numpy as np
    import torch
    from threadpoolctl import threadpool_limits
    from .owner_p1r3_profiles_v1 import inverse_budgets, distribution
    from .p1r3_components_v1 import Hadd
    from .p1r3_serving_components_v1 import CompiledHadd
    guard = threadpool_limits(1)
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    # One 20-way tie containing all15 source neighbors; one7-way view retaining
    # only5 source neighbors. The latter must keep three unreachable targets.
    profile = dict(eligible_reference_count=np.array([20, 7], np.int64),
        truth_offsets=np.array([0, 15, 30], np.int64), truth_weights=np.ones(30),
        rank_strictly_closer=np.array([0] * 20 + [-1] * 10, np.int64),
        rank_tie_count=np.array([20] * 15 + [7] * 5 + [0] * 10, np.int64))
    actual = inverse_budgets(profile)
    expected = np.array([[2, 5, 10, 15, 18], [3, 6, np.inf, np.inf, np.inf]])
    assert np.array_equal(actual, expected)
    # Independent exhaustive integer grid also covers unequal fractional source
    # weights and a tie crossing more than one target.
    p = dict(eligible_reference_count=np.array([25], np.int64),
        truth_offsets=np.array([0, 25], np.int64), truth_weights=np.array([1.] * 5 + [.5] * 20),
        rank_strictly_closer=np.array([0] * 5 + [5] * 20, np.int64),
        rank_tie_count=np.array([5] * 5 + [20] * 20, np.int64))
    exhaustive = []
    for target in (1.5, 3.75, 7.5, 11.25, 13.5):
        valid = []
        for b in range(26):
            mass = sum(float(w) * min(1., max(0., (b - int(s)) / int(t)))
                       for w, s, t in zip(p['truth_weights'], p['rank_strictly_closer'], p['rank_tie_count']))
            if mass >= target:
                valid.append(b)
        exhaustive.append(min(valid) if valid else np.inf)
    assert np.array_equal(inverse_budgets(p)[0], np.asarray(exhaustive))
    d = distribution(np.array([0., 1., 2., np.inf, np.nan]))
    assert d['natural_mean'] is None and d['conditional_defined_mean'] == 'positive_infinity'
    assert d['undefined'] == 1 and d['positive_infinity'] == 1 and d['defined_quantiles']['0.5'] == 1.
    # The registered natural mean must not lose the middle unit to cancellation.
    assert distribution(np.array([1e16, 1., -1e16]))['natural_mean'] == 1. / 3.
    model = Hadd().eval().requires_grad_(False)
    with torch.no_grad():
        model.first.weight.zero_()
        model.first.bias.zero_()
        model.V.zero_()
        model.bias.fill_(1.)
        model.U.zero_()
        model.B.zero_()
        model.B[:, :3] = torch.eye(3)
        for node in range(1, 31):
            model.U[node - 1, :3, 0] = torch.tensor([node, 2 * node, 3 * node])
    head = CompiledHadd(model).eval()
    assert sum(v.numel() for v in head.parameters()) == 67520
    path = torch.tensor([[1, 3, 7, 15], [2, 5, 11, 23], [2, 6, 14, 30]], dtype=torch.int64)
    t = torch.zeros((3, 64))
    root = torch.tensor([[.5, 1., 2.], [3., 4., 5.], [-2., -1., 0.]])
    result = head(t, root, path)
    constant = 1. / (1. + math.exp(-1.))
    independent = root.double()[:, None, :] + constant * path.double().cumsum(1)[:, :, None] * torch.tensor([1., 2., 3.]).double()
    max_error = float((result.double() - independent).abs().max())
    assert max_error < 2e-5
    assert torch.equal(result, model(t, root, path, canonical=True, compiled=True))
    # Standalone reconstruction needs only the67520-value compiled state.
    state = out / 'retained/compiled-fixture.pt'
    torch.save(head.state_dict(), state)
    restored = CompiledHadd().eval()
    restored.load_state_dict(torch.load(state, map_location='cpu', weights_only=True))
    assert torch.equal(result, restored(t, root, path))
    assert torch.equal(result[[2, 0, 2]], restored(t[[2, 0, 2]], root[[2, 0, 2]], path[[2, 0, 2]]))
    return dict(inverse_analytic_pass=True, inverse_exhaustive_grid_pass=True,
        infinite_undefined_denominators_pass=True, natural_fsum_pass=True,
        compiled_values=67520, independent_prefix_max_error=max_error,
        compiled_reference_exact=True, standalone_reload_exact=True, reorder_duplicates_exact=True,
        saved_fixture=bind(state), scope='Synthetic analytical CPU checks only. Full native point qualification, scientific outcomes and serving remain separate original consumers.')


def main(path):
    spec = read(path)
    out = Path(spec['output'])
    (out / 'retained').mkdir(parents=True, exist_ok=True)
    (out / 'scratch').mkdir(exist_ok=True)
    started = time.monotonic()
    try:
        result = run(out)
        write(out / 'result.json', dict(status='complete', result=result, elapsed_seconds=time.monotonic() - started))
    except BaseException as exc:
        write(out / 'result.json', dict(status='failed', error=str(exc), traceback=traceback.format_exc(),
            scientific_rejection=False, elapsed_seconds=time.monotonic() - started))
        raise


if __name__ == '__main__':
    main(sys.argv[1])
