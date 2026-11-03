"""Independent fixed-field occupancy relaxation for one new query at a time."""
import numpy as np
from .fermi_loss import Occupancy
from .fermi_trust import decode

WIDTH = 4096


def hash_draws(ids, width=96):
    x = np.asarray(ids, np.uint64)[:, None]+np.arange(width, dtype=np.uint64)[None, :]*np.uint64(0x9E3779B97F4A7C15)
    x = (x^(x >> np.uint64(30)))*np.uint64(0xBF58476D1CE4E5B9)
    x = (x^(x >> np.uint64(27)))*np.uint64(0x94D049BB133111EB)
    return x^(x >> np.uint64(31))


def stencil(ids, anchors, query_owner, train_owner, nearest, order, begin, count):
    mask = train_owner[anchors] == query_owner[:, None]
    active = mask.any(axis=1)
    chosen = anchors[np.arange(len(anchors)), np.argmax(mask, axis=1)]
    near = nearest[chosen]
    append = mask & ~(anchors[:, :, None] == near[:, None, :]).any(axis=2)
    candidate = np.c_[near, np.where(append, anchors, chosen[:, None])]
    valid = np.c_[np.ones_like(near, bool), append]
    label = np.c_[(near[:, :, None] == anchors[:, None, :]).any(axis=2), append]
    far = order[begin[query_owner, None]+(hash_draws(ids) % count[query_owner, None].astype(np.uint64)).astype(np.int64)]
    allowed = ~((far[:, :, None] == candidate[:, None, :]) & valid[:, None, :]).any(axis=2)
    assert (allowed.sum(axis=1) >= 32).all()
    pick = np.argsort(~allowed, axis=1, kind='stable')[:, :32]
    far = np.take_along_axis(far, pick, axis=1)
    weights = np.c_[valid.astype(np.float64), np.repeat(((count[query_owner]-valid.sum(axis=1))/32)[:, None], 32, axis=1)]
    candidate = np.c_[candidate, far]
    label = np.c_[label, np.zeros_like(far, bool)]
    assert np.all(train_owner[candidate[active]] == query_owner[active, None])
    np.testing.assert_allclose(weights.sum(axis=1), count[query_owner], atol=1e-12, rtol=0)
    np.testing.assert_array_equal(label.sum(axis=1)[active], mask.sum(axis=1)[active])
    return chosen, candidate, weights, label, active


def optimize(torch, base, lower, upper, scale, coordinates, weights, labels, radius, steps=64):
    n = len(base)
    assert 0 < n <= WIDTH
    # Fixed shape and fixed row reductions preserve independent-request arithmetic.
    def tensor(a):
        padded = np.repeat(np.asarray(a[:1]), WIDTH, axis=0)
        padded[:n] = a
        return torch.as_tensor(padded, dtype=torch.float64, device='cuda')
    b, lo, hi, s, target, w, y = map(tensor, (base, lower, upper, scale, coordinates, weights, labels))
    delta = torch.nn.Parameter(torch.zeros((WIDTH, 2), dtype=torch.float64, device='cuda'))
    optimizer = torch.optim.Adam([delta], lr=.05)
    for step in range(steps):
        optimizer.zero_grad(set_to_none=True)
        q = decode(b, delta, lo, hi, s, radius)
        energy = (((q[:, None]-target).square().sum(dim=2)/s[:, None].square()).clamp_min(1e-12)).log()
        probability = Occupancy.apply(energy, w, .1, 15)
        loss = -(probability*y).sum()/15+.01*((q-b)/s[:, None]).square().sum()/2
        # Sum, not mean: each independent point sees identical gradients for any request size.
        loss.backward()
        optimizer.param_groups[0]['lr'] = .05*.5*(1+np.cos(np.pi*step/steps))
        optimizer.step()
    with torch.no_grad():
        value = decode(b, delta, lo, hi, s, radius)[:n].cpu().numpy()
    assert np.isfinite(value).all()
    assert (np.linalg.norm(value-base, axis=1)/scale <= radius+1e-10).all()
    assert ((value >= lower) & (value <= upper)).all()
    return value


def qualify():
    from .prepare import setup
    from .common import ROOT, Path, bind, read, write, now
    torch = setup()
    rng = np.random.default_rng(20261024)
    n = 4096
    teacher = rng.uniform(-.8, .8, (n, 2))
    owners = np.repeat(np.arange(4), n//4)
    nearest = np.empty((n, 128), np.int32)
    from scipy.spatial import cKDTree
    for cell in range(4):
        rows = np.flatnonzero(owners == cell)
        nearest[rows] = rows[cKDTree(teacher[rows]).query(teacher[rows], k=128)[1]]
    ids = np.arange(12, dtype=np.uint64)+117
    qo = np.arange(12) % 4
    anchors = rng.integers(0, n, (12, 15), dtype=np.int32)
    for row in range(12):
        anchors[row, 0] = qo[row]*1024+row
        assert len(np.unique(anchors[row])) == 15
    order = np.arange(n)
    begin, count = np.arange(4)*1024, np.full(4, 1024)
    chosen, candidate, weights, labels, active = stencil(ids, anchors, qo, owners, nearest, order, begin, count)
    assert active.all()
    # Independently count exact-vs-sampled source support and source15 denominator.
    for row in range(12):
        exact = candidate[row, :143][weights[row, :143] > 0]
        assert len(np.unique(exact)) == len(exact)
        assert not set(candidate[row, 143:]) & set(exact)
        truth = set(anchors[row][owners[anchors[row]] == qo[row]])
        assert set(candidate[row][labels[row]]) == truth
        assert weights[row, 143] == (1024-len(exact))/32
    hashes = hash_draws(ids)
    actual = hashes % count[qo, None].astype(np.uint64)
    for row in range(len(ids)):
        np.testing.assert_array_equal(actual[row], [int(v) % int(count[qo[row]]) for v in hashes[row]])
    old = stencil(ids[::-1], anchors[::-1], qo[::-1], owners, nearest, order, begin, count)
    for a, b in zip(old, (chosen, candidate, weights, labels, active)):
        np.testing.assert_array_equal(a, b[::-1])
    base = teacher[chosen]
    lower, upper = -np.ones_like(base), np.ones_like(base)
    scale = np.full(len(ids), .08)
    for radius in (.25, 1.):
        args = [base, lower, upper, scale, teacher[candidate], weights, labels]
        expected = optimize(torch, *args, radius, steps=8)
        np.testing.assert_array_equal(optimize(torch, *[a[::-1] for a in args], radius, steps=8), expected[::-1])
        for row in (0, 5, 11):
            np.testing.assert_array_equal(optimize(torch, *[a[row:row+1] for a in args], radius, steps=8)[0], expected[row])
        assert np.any(expected != base)
    assert read(ROOT/'reports/round13-trust-qualification-v1.json')['status'] == 'passed'
    write(ROOT/'reports/round21-query-fermi-qualification-v2.json', dict(status='passed',
        source_labels_and_population_weights_scalar_replayed=True, exact_candidate_uniqueness=True,
        sampled_remainder_disjoint=True, single_and_permuted_request_bitwise=True,
        finite_bounded_nonidentity_updates=True, canonical_width=WIDTH,
        core=bind(Path(__file__)), occupancy=bind(Path(__file__).with_name('fermi_loss.py')),
        trust=bind(Path(__file__).with_name('fermi_trust.py')),
        registration=bind(ROOT/'registrations/round21-v2.json'), completed_utc=now()))
    print('QUERY OCCUPANCY QUALIFIED', flush=True)


if __name__ == '__main__':
    qualify()
