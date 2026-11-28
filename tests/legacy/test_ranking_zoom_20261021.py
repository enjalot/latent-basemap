from copy import deepcopy
from types import SimpleNamespace
import torch
from experiments.ranking_zoom_20261021.ranking import relative_ranking_loss, RankingAuxiliary


def test_ranking_is_scale_and_translation_invariant():
    gen = torch.Generator().manual_seed(4)
    a, p, n = [torch.randn(64, 2, generator=gen) for _ in range(3)]
    expected = relative_ranking_loss(a, p, n)
    for scale in (.0001, .1, 10., 10000.):
        actual = relative_ranking_loss(scale*a, scale*p, scale*n)
        torch.testing.assert_close(actual, expected, rtol=2e-6, atol=1e-7)
    torch.testing.assert_close(relative_ranking_loss(a+8, p+8, n+8), expected)


def test_ranking_gradient_repels_wrong_neighbor_and_attracts_positive():
    a = torch.tensor([[0., 0.]], requires_grad=True)
    p = torch.tensor([[2., 0.]], requires_grad=True)
    n = torch.tensor([[.5, 0.]], requires_grad=True)
    loss = relative_ranking_loss(a, p, n)
    loss.backward()
    assert p.grad[0, 0] > 0 and n.grad[0, 0] < 0
    assert all(torch.isfinite(x.grad).all() for x in (a, p, n))
    improved = relative_ranking_loss(a.detach(), torch.tensor([[.5, 0.]]), torch.tensor([[2., 0.]]))
    assert improved < loss


def test_collapsed_triplets_have_finite_loss_and_gradients():
    a, p, n = [torch.zeros((3, 2), requires_grad=True) for _ in range(3)]
    loss = relative_ranking_loss(a, p, n)
    loss.backward()
    assert torch.isfinite(loss)
    assert all(torch.isfinite(x.grad).all() for x in (a, p, n))


def test_zero_weight_control_preserves_base_gradient_and_global_rng():
    torch.manual_seed(6)
    features = torch.randn(30, 3)
    plain = torch.nn.Linear(3, 2)
    control = deepcopy(plain)
    target = torch.randn(30, 2)
    base_loss = (plain(features)-target).square().mean()
    base_loss.backward()
    auxiliary = RankingAuxiliary([[0, 1, 2], [3, 4, 5]], weight=0., count=8, device='cpu')
    trainer = SimpleNamespace(model=control, use_amp=False, _X_dev=SimpleNamespace(tensor=features))
    before = torch.get_rng_state().clone()
    control_loss = (control(features)-target).square().mean() + auxiliary(trainer)
    control_loss.backward()
    assert torch.equal(before, torch.get_rng_state())
    for a, b in zip(plain.parameters(), control.parameters()):
        torch.testing.assert_close(a.grad, b.grad, rtol=0, atol=0)
    assert auxiliary.calls == 1


def test_coincident_triplet_diagnostic_is_exact_and_does_not_hide_zero_gradient():
    features = torch.tensor([[1., 0.], [0., 1.], [-1., 0.]])
    model = torch.nn.Linear(2, 2)
    with torch.no_grad():
        model.weight.zero_()
    auxiliary = RankingAuxiliary([[0, 1, 2]], weight=.2, count=8, device='cpu')
    trainer = SimpleNamespace(model=model, use_amp=False, _X_dev=SimpleNamespace(tensor=features))
    loss = auxiliary(trainer)
    loss.backward()
    assert auxiliary.coincident_triplets.item() == 8 and auxiliary.calls == 1
    assert auxiliary.coordinate_dtype == 'torch.float32'
    assert all(torch.equal(p.grad, torch.zeros_like(p.grad)) for p in model.parameters())
