"""Optimize the empirical geometry after both queries and references are masked."""
from .common import *
from .prepare import setup
from .fermi_loss import Occupancy
from .fermi_trust import decode
from .masked_candidates import centers_for
from .pushforward_candidates import candidates
import numpy as np
import sys
import time


def run(parent):
    torch = setup()
    start = time.monotonic()
    rp = ROOT/'registrations/round33-v1.json'
    reg = read(rp)
    assert parent == reg['parent']
    qp = ROOT/'reports/round33-pushforward-qualification-v1.json'
    qualification = read(qp)
    assert qualification['status'] == 'passed'
    assert qualification['core'] == bind(Path(__file__).with_name('pushforward_candidates.py'))
    assert qualification['occupancy'] == bind(Path(__file__).with_name('fermi_loss.py'))
    from .scale_place_v2 import context
    from .scale_fermi import candidates as original_candidates
    manifest, fp, fit, partition, geo, coarse_parent, coarse_base, tc, routed = context(parent)
    world = np.asarray(tc, np.float64)
    owner = np.load(partition['owner']['path'])
    np.testing.assert_array_equal(routed[:, 1], owner)
    assert not routed[:, 0].any()
    graph = manifest['source_graph']['indices']
    assert bind(graph['path']) == graph
    positive = np.asarray(np.load(graph['path'], mmap_mode='r')[:, :15])
    centers, active = centers_for(owner, positive)
    assert read(ROOT/'reports/round29-masked-qualification-v2.json')['status'] == 'passed'
    fields = original_candidates(world, owner, positive)
    neighbor_radius = fields[-1]
    del fields
    scale = np.empty(len(owner), np.float64)
    for cell in np.unique(owner):
        scale[owner == cell] = max(float(np.median(neighbor_radius[owner == cell])), 1e-6)
    del neighbor_radius
    _, lower_array, upper_array = geo.route(coarse_base)
    def tensor(x, dtype=None):
        return torch.as_tensor(x, dtype=dtype, device='cuda')
    base, lower, upper = map(tensor, (world, lower_array.astype(np.float64), upper_array.astype(np.float64)))
    scale_t = tensor(scale)
    center_t = tensor(centers, torch.long)
    count = np.bincount(owner)
    order = np.argsort(owner, kind='stable')
    begin = np.r_[0, np.cumsum(count)[:-1]]
    own_t, count_t, order_t, begin_t = tensor(owner, torch.long), tensor(count), tensor(order), tensor(begin)
    def field(current):
        ci, cv, cw, cl, mass = candidates(current, owner, positive, centers)
        return tensor(ci, torch.long), tensor(cv), tensor(cw), tensor(cl), mass
    ci, cv, cw, cl, mass = field(world)
    delta = torch.nn.Parameter(torch.zeros(world.shape, dtype=torch.float32, device='cuda'))
    np.testing.assert_array_equal(decode(base, delta, lower, upper, scale_t, 1.).detach().cpu(), world)
    optimizer = torch.optim.Adam([delta], lr=.02)
    generator = torch.Generator(device='cuda').manual_seed(42+71124)
    steps = 8192
    trace, refreshes = [], []
    for step in range(steps):
        if step and step % 1024 == 0:
            t = time.monotonic()
            with torch.no_grad():
                current = decode(base, delta, lower, upper, scale_t, 1.).cpu().numpy()
            ci, cv, cw, cl, repeated_mass = field(current)
            np.testing.assert_array_equal(repeated_mass, mass)
            refreshes.append(dict(step=step, seconds=time.monotonic()-t))
        anchor = torch.randint(len(owner), (512,), generator=generator, device='cuda')
        query_node = center_t[anchor]
        cells = own_t[anchor]
        counts, begins = count_t[cells], begin_t[cells]
        far_batches, allowed_batches = [], []
        for attempt in range(32):
            draws = (torch.rand((512, 96), generator=generator, device='cuda')*counts[:, None]).long()
            reference_rows = order_t[begins[:, None]+draws]
            far = center_t[reference_rows]
            allowed = (reference_rows != anchor[:, None]) & ~((far[:, :, None] == ci[anchor, None, :]) & cv[anchor, None, :]).any(dim=2)
            far_batches.append(far)
            allowed_batches.append(allowed)
            all_allowed = torch.cat(allowed_batches, dim=1)
            if bool((all_allowed.sum(dim=1) >= 32).all()):
                break
        else:
            raise AssertionError('Bounded reference-point rejection sampling failed')
        all_far = torch.cat(far_batches, dim=1)
        choice = torch.argsort((~all_allowed).long(), dim=1, stable=True)[:, :32]
        far = all_far.gather(1, choice)
        candidate = torch.cat((ci[anchor], far), dim=1)
        remainder = counts-1-cw[anchor].sum(dim=1)
        assert (remainder > 0).all()
        weight = torch.cat((cw[anchor].double(), (remainder.double()/32)[:, None].expand(-1, 32)), dim=1)
        label = torch.cat((cl[anchor].double(), torch.zeros((512, 32), dtype=torch.float64, device='cuda')), dim=1)
        optimizer.zero_grad(set_to_none=True)
        q = decode(base[query_node], delta[query_node], lower[query_node], upper[query_node], scale_t[query_node], 1.)
        other = decode(base[candidate], delta[candidate], lower[candidate], upper[candidate], scale_t[candidate], 1.)
        energy = (q[:, None]-other).square().sum(dim=2).div(scale_t[anchor, None].square()).clamp_min(1e-12).log()
        probability = Occupancy.apply(energy, weight, .1, 15)
        retrieval = -(probability*label).sum(dim=1).mean()/15
        movement = ((q-base[query_node])/scale_t[anchor, None]).square().mean()
        loss = retrieval+.01*movement
        loss.backward()
        torch.nn.utils.clip_grad_value_([delta], 4.)
        optimizer.param_groups[0]['lr'] = .02*.5*(1+np.cos(np.pi*step/steps))
        optimizer.step()
        if step % 1024 == 0:
            assert torch.isfinite(delta).all()
            cardinality = float(abs((probability*weight).sum(dim=1)-15).max())
            mass_error = float(abs(weight.sum(dim=1)-(counts-1)).max())
            assert cardinality < 1e-8 and mass_error < 1e-8
            trace.append(dict(step=step, retrieval=float(retrieval.detach()), movement=float(movement.detach()),
                cardinality_error=cardinality, reference_mass_error=mass_error, rejection_batches=attempt+1))
            print('PUSHFORWARD FIT', step, trace[-1], flush=True)
    with torch.no_grad():
        result = decode(base, delta, lower, upper, scale_t, 1.).cpu().numpy()
    displacement = np.linalg.norm(result-world, axis=1)/scale
    assert displacement.max() <= 1+1e-9
    audit = geo.audit(coarse_base, result)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    name = parent+'-pushforwardfermi-t01-r1-u8192-s42'
    out = ROOT/'fits'/name
    out.mkdir()
    for key, arr in [('coordinates.f64.npy', result), ('local.f32.npy', result.astype(np.float32)),
                     ('proxy_centers.i32.npy', centers), ('proxy_mass.i32.npy', mass)]:
        np.save(out/key, arr)
    extra = {'coarse_parent': fit['coarse_parent']} if 'coarse_parent' in fit else {}
    write(out/'fit.json', dict(status='complete', name=name, parent=bind(fp), partition=fit['partition'], **extra,
        coordinates=bind(out/'coordinates.f64.npy'), local=bind(out/'local.f32.npy'), local_coordinates_are_world=True,
        proxy_centers=bind(out/'proxy_centers.i32.npy'), proxy_reference_mass=bind(out/'proxy_mass.i32.npy'),
        occupied_proxy_centers=int((mass > 0).sum()), reference_mass_quantiles=np.quantile(mass, [0, .5, .95, 1]).tolist(),
        proxy_available_fraction=float(active.mean()), source_graph=manifest['source_graph'],
        engine='both_sided_pushforward_fermi', training_rows=len(owner), dimension=2, steps=steps, seed=42,
        selection_roles=['train_2m'], training_only_support=True, protected_roles_opened=False,
        containment=audit, fixed_original_bounds=True, initial_coordinates_replayed_bitwise=True,
        displacement_cap_radius=1., displacement_over_initial_map15_radius_quantiles=np.quantile(displacement, [0, .5, .95, 1]).tolist(),
        trace=trace, candidate_refreshes=refreshes, candidate_refresh_interval=1024,
        surrogate='Queries and reference identities both map to their nearest retained nonself training source anchor. Exact candidate weights count coalesced reference identities, subtracting only the current query identity. Positive labels count mapped source15 identities. Far draws sample remaining reference identities, not unique centers. No pointwise source-positive or total reference mass is discarded by coalescing.',
        approximation='Finite sampled candidate threshold gradient, not unbiased; approximate source15 graph, fixed nearest-anchor proxy and fitted teacher exposure remain. This is not leave-one-out retraining or new heldout evidence.',
        optimizer='Adam.02cosine,8192updates,512queries/update,gradclip4,original-position penalty.01,cap1initialowner map15medianradius',
        qualification=bind(qp), candidate_core=bind(Path(__file__).with_name('pushforward_candidates.py')),
        occupancy_core=bind(Path(__file__).with_name('fermi_loss.py')), source=bind(Path(__file__)), registration=bind(rp),
        elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('PUSHFORWARD COMPLETE', name, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(sys.argv[1])
