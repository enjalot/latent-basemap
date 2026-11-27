"""Cross-child interactions with every coordinate constrained to its frozen leaf."""
from .common import *
from .prepare import setup
from .fermi_loss import Occupancy
from .fermi_trust import decode
import numpy as np
import time
import sys


from .nested_fermi import candidates


def run(parent, context, radius='1', steps='8192', seed='42'):
    torch = setup()
    start = time.monotonic()
    steps, seed = int(steps), int(seed)
    radius = float(radius)
    rp = ROOT/'registrations/round28-v1.json'
    reg = read(rp)
    assert [parent, context, radius, steps, seed] in reg['cases']
    assert read(ROOT/'reports/round28-halo-qualification-v1.json')['status']=='passed'
    arm='tau0.1'
    assert read(ROOT/'reports/round13-trust-qualification-v1.json')['status'] == 'passed'
    fp = ROOT/'fits'/parent/'fit.json'
    fit = read(fp)
    partition = read(fit['partition']['path'])
    world = np.load(fit['coordinates']['path'])
    child_owner = np.load(partition['owner']['path'])
    ancestor = np.load(partition['ancestor']['path'])
    owner = ancestor[child_owner] if context=='parent_halo' else child_owner
    assert context in ('child_only','parent_halo')
    parent_partition=read(partition['parent_partition']['path'])
    parent_lo=np.load(parent_partition['lower']['path']);parent_hi=np.load(parent_partition['upper']['path'])
    positive = np.load(ROOT/'data/legacy255k/knn50.i32.npy', mmap_mode='r')[:, :15]
    lo, hi = np.load(partition['lower']['path']), np.load(partition['upper']['path'])
    count = np.bincount(owner)
    order = np.argsort(owner, kind='stable')
    begin = np.r_[0, np.cumsum(count)[:-1]]
    _, _, _, neighbor_radius = candidates(world, child_owner, positive)
    indices, valid, labels, _ = candidates(world, owner, positive)
    assert isinstance(radius, float)
    scale = np.empty(len(owner), np.float64)
    for cell in np.unique(child_owner):
        scale[child_owner == cell] = max(float(np.median(neighbor_radius[child_owner == cell])), 1e-6)
    def tensor(a, dtype=None):
        return torch.as_tensor(a, dtype=dtype, device='cuda')
    base, lower, upper = tensor(world), tensor(lo[child_owner]), tensor(np.nextafter(hi[child_owner], -np.inf))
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
    assert np.isfinite(result).all() and np.all((result >= lo[child_owner]) & (result < hi[child_owner]))
    assert np.all((result >= parent_lo[ancestor[child_owner]]) & (result < parent_hi[ancestor[child_owner]]))
    name = parent+f'-halo_{context}-r{radius:g}-u{steps}-s{seed}'
    out = ROOT/'fits'/name
    out.mkdir()
    np.save(out/'coordinates.f64.npy', result)
    np.save(out/'local.f32.npy', result.astype(np.float32))
    displacement = np.linalg.norm(result-world, axis=1)/scale
    assert displacement.max() <= radius+1e-9
    write(out/'fit.json', dict(status='complete', name=name, parent=bind(fp), partition=fit['partition'],
        coordinates=bind(out/'coordinates.f64.npy'), local=bind(out/'local.f32.npy'), engine='halo_'+context,loss_context=context,child_and_original_coarse_owners_preserved=True, displacement_cap_radius=radius,
        local_coordinates_are_world=True, steps=steps, seed=seed, trace=trace, candidate_refreshes=refreshes,
        source_graph=bind(ROOT/'data/legacy255k/graph.json'), source=bind(Path(__file__)),
        core=bind(Path(__file__).with_name('fermi_loss.py')), trust_core=bind(Path(__file__).with_name('fermi_trust.py')), registration=bind(rp),
        fixed_original_bounds=True, original_coordinates_at_zero_displacement_exact=True,
        parent_partition=partition['parent_partition'],movement_scale='Frozen initial within-child median map15radius, identical in both arms',
        retained_positive_fraction=float((owner[positive]==owner[:,None]).mean()),
        source_neighbors_outside_child_inside_parent_fraction=float(((child_owner[positive]!=child_owner[:,None])&(ancestor[child_owner[positive]]==ancestor[child_owner,None])).mean()),
        displacement_over_initial_map15_radius_quantiles=np.quantile(displacement, [0, .5, .95, 1]).tolist(),
        surrogate='Expected15occupied candidates; near64plusretainedsource15 and32weightedfar samples from either child or parent context. Every point decodes inside its own immutable child. Parent-halo arm changes interaction support only; both arms share initial layout, withinchild movementscale, updatecount and cap.',
        approximation='Candidate and finite-sample implicit-threshold surrogate; no unbiased-gradient claim. Hard-neighbor proposals refreshed every1024updates. Source truth never used by optimizer.',
        optimizer='Adam.02cosine,512anchors/update, gradient value clip4; initial-position penalty.01 and Euclidean displacement cap in initial owner median map15radius units',
        fit_seconds=time.monotonic()-t, elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('CARDINALITY FIT COMPLETE', name, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
