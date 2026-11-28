"""Optimize a fixed15-neighbor occupancy inside immutable original rectangles."""
from .common import *
from .prepare import setup
from .fermi_loss import Occupancy
from .fermi_trust import decode
import numpy as np
import time
import sys


def candidates(world, owner, positive):
    from scipy.spatial import cKDTree
    n = len(owner)
    near = np.empty((n, 64), np.int32)
    radius = np.empty(n, np.float64)
    for cell in np.unique(owner):
        rows = np.flatnonzero(owner == cell)
        assert len(rows) > 96
        tree = cKDTree(world[rows])
        for first in range(0, len(rows), 4096):
            selected = rows[first:first+4096]
            distance, local = tree.query(world[selected], k=66, workers=4)
            indices = rows[local]
            allowed = indices != selected[:, None]
            pick = np.argsort(~allowed, axis=1, kind='stable')[:, :64]
            near[selected] = np.take_along_axis(indices, pick, axis=1)
            radius[selected] = np.take_along_axis(distance, pick, axis=1)[:, 14]
    inside = owner[positive] == owner[:, None]
    append = inside & ~(positive[:, :, None] == near[:, None, :]).any(axis=2)
    indices = np.c_[near, np.where(append, positive, np.arange(n)[:, None])]
    valid = np.c_[np.ones_like(near, bool), append]
    label = np.c_[(near[:, :, None] == positive[:, None, :]).any(axis=2), append]
    assert not np.any((indices == np.arange(n)[:, None]) & valid)
    assert np.all(owner[indices] == owner[:, None])
    assert np.all(label.sum(axis=1) == inside.sum(axis=1))
    return indices, valid, label, radius


def run(parent, arm, radius='1', steps='8192', seed='42'):
    torch = setup()
    start = time.monotonic()
    steps, seed = int(steps), int(seed)
    radius = float(radius)
    rp = ROOT/'registrations/round19-v1.json'
    reg = read(rp)
    assert [parent, arm, radius, steps, seed] in reg['cases']
    assert read(ROOT/'reports/round13-trust-qualification-v1.json')['status'] == 'passed'
    fp = ROOT/'fits'/parent/'fit.json'
    fit = read(fp)
    partition = read(fit['partition']['path'])
    world = np.load(fit['coordinates']['path'])
    owner = np.load(partition['owner']['path'])
    positive = np.load(ROOT/'data/legacy255k/knn50.i32.npy', mmap_mode='r')[:, :15]
    lo, hi = np.load(partition['lower']['path']), np.load(partition['upper']['path'])
    count = np.bincount(owner)
    order = np.argsort(owner, kind='stable')
    begin = np.r_[0, np.cumsum(count)[:-1]]
    indices, valid, labels, neighbor_radius = candidates(world, owner, positive)
    assert isinstance(radius, float)
    scale = np.empty(len(owner), np.float64)
    for cell in np.unique(owner):
        scale[owner == cell] = max(float(np.median(neighbor_radius[owner == cell])), 1e-6)
    def tensor(a, dtype=None):
        return torch.as_tensor(a, dtype=dtype, device='cuda')
    base, lower, upper = tensor(world), tensor(lo[owner]), tensor(np.nextafter(hi[owner], -np.inf))
    scale_t = tensor(scale)
    own_t, count_t, order_t, begin_t = tensor(owner, torch.long), tensor(count), tensor(order), tensor(begin)
    ci, cv, cl = tensor(indices, torch.long), tensor(valid), tensor(labels)
    delta = torch.nn.Parameter(torch.zeros(world.shape, dtype=torch.float32, device='cuda'))
    np.testing.assert_array_equal(decode(base, delta, lower, upper, scale_t, radius).detach().cpu(), world)
    optimizer = torch.optim.Adam([delta], lr=.02)
    generator = torch.Generator(device='cuda').manual_seed(seed+71124)
    trace, refreshes = [], []
    t = time.monotonic()
    for step in range(steps):
        if step and step % 1024 == 0:
            refresh_start = time.monotonic()
            with torch.no_grad():
                current = decode(base, delta, lower, upper, scale_t, radius).cpu().numpy()
            indices, valid, labels, _ = candidates(current, owner, positive)
            ci, cv, cl = tensor(indices, torch.long), tensor(valid), tensor(labels)
            refreshes.append(dict(step=step, seconds=time.monotonic()-refresh_start))
        anchor = torch.randint(len(owner), (512,), generator=generator, device='cuda')
        cells = own_t[anchor]
        counts, begins = count_t[cells], begin_t[cells]
        draws = (torch.rand((512, 96), generator=generator, device='cuda')*counts[:, None]).long()
        far = order_t[begins[:, None]+draws]
        allowed = (far != anchor[:, None]) & ~((far[:, :, None] == ci[anchor, None, :]) & cv[anchor, None, :]).any(dim=2)
        assert (allowed.sum(dim=1) >= 32).all()
        choice = torch.argsort((~allowed).long(), dim=1, stable=True)[:, :32]
        far = far.gather(1, choice)
        candidate = torch.cat((ci[anchor], far), dim=1)
        remainder = counts-1-cv[anchor].sum(dim=1)
        weight = torch.cat((cv[anchor].double(), (remainder.double()/32)[:, None].expand(-1, 32)), dim=1)
        label = torch.cat((cl[anchor].double(), torch.zeros((512, 32), dtype=torch.float64, device='cuda')), dim=1)
        optimizer.zero_grad(set_to_none=True)
        q = decode(base[anchor], delta[anchor], lower[anchor], upper[anchor], scale_t[anchor], radius)
        other = decode(base[candidate], delta[candidate], lower[candidate], upper[candidate], scale_t[candidate], radius)
        energy = ((q[:, None]-other).square().sum(dim=2)/scale_t[anchor, None].square()).clamp_min(1e-12).log()
        if arm == 'anneal':
            temperature = .1+.7*.5*(1+np.cos(np.pi*step/steps))
        else:
            temperature = float(arm[3:])
        occupancy = Occupancy.apply(energy, weight, temperature, 15)
        retrieval = -(occupancy*label).sum(dim=1).mean()/15
        movement = ((q-base[anchor])/scale_t[anchor, None]).square().mean()
        loss = retrieval+.01*movement
        loss.backward()
        torch.nn.utils.clip_grad_value_([delta], 4.)
        optimizer.param_groups[0]['lr'] = .02*.5*(1+np.cos(np.pi*step/steps))
        optimizer.step()
        if step % 1024 == 0:
            assert torch.isfinite(delta).all()
            cardinality_error = float(abs((occupancy*weight).sum(dim=1)-15).max())
            assert cardinality_error < 1e-8
            trace.append(dict(step=step, temperature=temperature, retrieval=float(retrieval.detach()),
                movement=float(movement.detach()), cardinality_max_error=cardinality_error))
            print('CARDINALITY FIT', arm, step, trace[-1], flush=True)
    with torch.no_grad():
        result = decode(base, delta, lower, upper, scale_t, radius).cpu().numpy()
    assert np.isfinite(result).all() and np.all((result >= lo[owner]) & (result < hi[owner]))
    name = parent+f'-trustfermi_{arm}-r{radius:g}-u{steps}-s{seed}'
    out = ROOT/'fits'/name
    out.mkdir()
    np.save(out/'coordinates.f64.npy', result)
    np.save(out/'local.f32.npy', result.astype(np.float32))
    displacement = np.linalg.norm(result-world, axis=1)/scale
    assert displacement.max() <= radius+1e-9
    write(out/'fit.json', dict(status='complete', name=name, parent=bind(fp), partition=fit['partition'],
        coordinates=bind(out/'coordinates.f64.npy'), local=bind(out/'local.f32.npy'), engine='trustfermi_'+arm, displacement_cap_radius=radius,
        local_coordinates_are_world=True, steps=steps, seed=seed, trace=trace, candidate_refreshes=refreshes,
        source_graph=bind(ROOT/'data/legacy255k/graph.json'), source=bind(Path(__file__)),
        core=bind(Path(__file__).with_name('fermi_loss.py')), trust_core=bind(Path(__file__).with_name('fermi_trust.py')), registration=bind(rp),
        fixed_original_bounds=True, original_coordinates_at_zero_displacement_exact=True,
        displacement_over_initial_map15_radius_quantiles=np.quantile(displacement, [0, .5, .95, 1]).tolist(),
        surrogate='Expected15occupied candidates; exact near64plusretained source15,32uniform remainder samples weighted by remaining window population. Global source15denominator unchanged.',
        approximation='Candidate and finite-sample implicit-threshold surrogate; no unbiased-gradient claim. Hard-neighbor proposals refreshed every1024updates. Source truth never used by optimizer.',
        optimizer='Adam.02cosine,512anchors/update, gradient value clip4; initial-position penalty.01 and Euclidean displacement cap in initial owner median map15radius units',
        fit_seconds=time.monotonic()-t, elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('CARDINALITY FIT COMPLETE', name, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
