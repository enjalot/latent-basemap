"""CPU invariants and static-control equivalence, not a benchmark quality test."""
import copy
import json
from pathlib import Path
import torch
from torch import nn
from .bootstrap import ROOT, sha, write
from .ranking import relative_ranking_loss
from .two_level import DiscreteSourceResidual


def equal_state(left, right):
    assert left.keys() == right.keys()
    assert all(torch.equal(left[k], right[k]) for k in left)


def run():
    torch.set_num_threads(2)
    torch.manual_seed(20261021)
    base = nn.Sequential(nn.Linear(8, 16), nn.BatchNorm1d(16), nn.GELU(), nn.Linear(16, 2)).eval()
    detail = nn.Sequential(nn.Linear(8, 16), nn.GELU(), nn.Linear(16, 2))
    static_base, static_detail = copy.deepcopy(base).requires_grad_(False).eval(), copy.deepcopy(detail)
    model = DiscreteSourceResidual(base, detail).train()
    assert not model.overview.training and all(not p.requires_grad for p in model.overview.parameters())
    before = copy.deepcopy(model.overview.state_dict())
    source = torch.randn(384, 8)
    with torch.no_grad():
        initial = static_base(source).clone()
    left = torch.optim.SGD(model.detail.parameters(), lr=.01)
    right = torch.optim.SGD(static_detail.parameters(), lr=.01)
    for _ in range(5):
        left.zero_grad(); right.zero_grad()
        actual = model(source, 1)
        with torch.no_grad():
            coarse = static_base(source)
        expected = coarse + static_detail(source)
        assert torch.equal(actual, expected)
        a, p, n = actual.reshape(128, 3, 2).unbind(1)
        b, q, m = expected.reshape(128, 3, 2).unbind(1)
        loss = relative_ranking_loss(a, p, n)
        control_loss = relative_ranking_loss(b, q, m)
        assert torch.equal(loss, control_loss) and torch.isfinite(loss)
        loss.backward(); control_loss.backward()
        for a, b in zip(model.detail.parameters(), static_detail.parameters()):
            assert torch.equal(a.grad, b.grad) and torch.isfinite(a.grad).all()
        left.step(); right.step()
        equal_state(model.detail.state_dict(), static_detail.state_dict())
        equal_state(model.overview.state_dict(), before)
        assert torch.equal(model(source, 0), initial)
    # Distinct sources with the same coarse address remain distinguishable.
    constant = nn.Linear(3, 2, bias=False)
    source_detail = nn.Linear(3, 2, bias=False)
    with torch.no_grad():
        constant.weight.zero_()
        source_detail.weight.copy_(torch.eye(3)[:2])
    probe = DiscreteSourceResidual(constant, source_detail)
    x = torch.eye(3)[:2]
    assert torch.equal(probe(x, 0)[0], probe(x, 0)[1])
    assert not torch.equal(probe(x, 1)[0], probe(x, 1)[1])
    for level in (-1, .5, 2):
        try:
            probe(x, level)
        except ValueError:
            pass
        else:
            raise AssertionError('unsupported level silently admitted')
    output = ROOT/'reports/two-level-structural-qualification-v1.json'
    assert not output.exists()
    write(output, dict(status='passed', scope='CPU structural qualification only; no benchmark training or quality result',
        exact_overview_after_training=True, frozen_parameters_and_running_buffers=True,
        source_access_separates_identical_coarse_addresses=True, nonregistered_levels_rejected=True,
        static_residual_equivalence=dict(updates=5, outputs_bitwise_equal=True,
                                        gradients_bitwise_equal=True, parameters_bitwise_equal=True),
        consequence='At one learned detail endpoint, this two-level model has exactly the same function and training trajectory as its static residual control. Endpoint improvement cannot be attributed to conditioning.',
        implementation_sha256=sha(Path(__file__).with_name('two_level.py')),
        qualification_sha256=sha(__file__), sealed_test_opened=False))
    print(json.dumps(dict(status='passed', overview='bitwise unchanged', static_control='identical trajectory')))


if __name__ == '__main__':
    run()
