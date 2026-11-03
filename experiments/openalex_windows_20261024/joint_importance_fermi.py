"""Optimize a fixed15-neighbor occupancy inside immutable original rectangles."""
from .common import *
from .prepare import setup
from .fermi_loss import Occupancy
from .fermi_trust import decode
from .importance_core import distribution
import numpy as np
import time
import sys


from .scale_potts_fermi import candidates


def run(panel, scheme, steps='8192'):
    torch = setup()
    qualification_path = ROOT/'reports/round55-importance-qualification-v1.json'
    qualification = read(qualification_path)
    assert qualification['status'] == 'passed' and qualification['core'] == bind(Path(__file__).with_name('importance_core.py'))
    start = time.monotonic()
    steps, seed = int(steps), 42
    radius, arm = 1., 'tau0.1'
    rp = ROOT/'registrations/round55-v1.json'
    reg = read(rp)
    assert scheme in reg['arms'] and steps == reg['steps'][panel]
    batch=reg['batch'][panel];parameters=reg['optimizer_parameters'][scheme];learning_rate=parameters['lr']
    if panel == 'projection-8000000':
        selection=read(ROOT/'registrations/round55-large-selection-v1.json')
        assert selection['launch_large'] and selection['arm']==scheme
    refresh_interval = max(1024, steps//8)
    assert read(ROOT/'reports/round13-trust-qualification-v1.json')['status'] == 'passed'
    fp=ROOT/'fits'/reg['parents'][panel]/'fit.json';fit=read(fp)
    partition=read(fit['partition']['path'])
    assert bind(fit['partition']['path'])==fit['partition']
    from .scale_geometry import Rectangles
    geo=Rectangles(partition)
    world=np.asarray(np.load(fit['coordinates']['path']),np.float64)
    owner=np.load(partition['owner']['path'])
    routed,lower_array,upper_array=geo.route(world)
    np.testing.assert_array_equal(routed[:,1],owner)
    assert not routed[:,0].any()
    graph_path=Path(fit['local_graph']['path']);graph=read(graph_path)
    assert bind(graph_path)==fit['local_graph'] and graph['partition']==fit['partition']
    positive=np.empty((len(world),15),np.int32);seen=np.zeros(len(world),bool)
    for binding in graph['files']:
        assert bind(binding['path'])==binding
        g=np.load(binding['path']);rows=g['rows'];ix=g['indices'][:,1:16]
        assert not seen[rows].any();seen[rows]=True;positive[rows]=rows[ix]
    assert seen.all() and not (positive==np.arange(len(owner))[:,None]).any()
    assert np.all(owner[positive]==owner[:,None])
    coarse_base=world
    lo, hi = np.load(partition['lower']['path']), np.load(partition['upper']['path'])
    count = np.bincount(owner)
    order = np.argsort(owner, kind='stable')
    begin = np.r_[0, np.cumsum(count)[:-1]]
    indices, valid, labels, neighbor_radius = candidates(world, owner, positive)
    assert isinstance(radius, float)
    scale = np.empty(len(owner), np.float64)
    for cell in np.unique(owner):
        scale[owner == cell] = max(float(np.median(neighbor_radius[owner == cell])), 1e-6)
    if reg['movement'] == 'particle':
        scale = np.clip(neighbor_radius, .25*scale, 4.*scale)
        scale = np.maximum(scale, 1e-6)
    def tensor(a, dtype=None):
        return torch.as_tensor(a, dtype=dtype, device='cuda')
    base, lower, upper = tensor(world), tensor(lower_array.astype(np.float64)), tensor(upper_array.astype(np.float64))
    scale_t = tensor(scale)
    own_t, count_t, order_t, begin_t = tensor(owner, torch.long), tensor(count), tensor(order), tensor(begin)
    ci, cv, cl = tensor(indices, torch.long), tensor(valid), tensor(labels)
    cumulative, probability = distribution(labels[:, :15].sum(axis=1), scheme)
    cdf_t, probability_t = tensor(cumulative), tensor(probability)
    delta = torch.nn.Parameter(torch.zeros(world.shape, dtype=torch.float32, device='cuda'))
    np.testing.assert_array_equal(decode(base, delta, lower, upper, scale_t, radius).detach().cpu(), world)
    optimizer = torch.optim.Adam([delta],lr=learning_rate,betas=tuple(parameters['betas']),eps=parameters['eps'])
    generator = torch.Generator(device='cuda').manual_seed(seed+71124)
    trace, refreshes = [], []
    t = time.monotonic()
    for step in range(steps):
        if step and step % refresh_interval == 0:
            refresh_start = time.monotonic()
            with torch.no_grad():
                current = decode(base, delta, lower, upper, scale_t, radius).cpu().numpy()
            indices, valid, labels, _ = candidates(current, owner, positive)
            ci, cv, cl = tensor(indices, torch.long), tensor(valid), tensor(labels)
            cumulative, probability = distribution(labels[:, :15].sum(axis=1), scheme)
            cdf_t, probability_t = tensor(cumulative), tensor(probability)
            refreshes.append(dict(step=step, seconds=time.monotonic()-refresh_start))
        draws_anchor = torch.rand((batch,), generator=generator, dtype=torch.float64, device='cuda')
        anchor = torch.searchsorted(cdf_t, draws_anchor, right=True)
        importance = 1/(len(owner)*probability_t[anchor])
        cells = own_t[anchor]
        counts, begins = count_t[cells], begin_t[cells]
        draws = (torch.rand((batch, 96), generator=generator, device='cuda')*counts[:, None]).long()
        far = order_t[begins[:, None]+draws]
        allowed = (far != anchor[:, None]) & ~((far[:, :, None] == ci[anchor, None, :]) & cv[anchor, None, :]).any(dim=2)
        assert (allowed.sum(dim=1) >= 32).all()
        choice = torch.argsort((~allowed).long(), dim=1, stable=True)[:, :32]
        far = far.gather(1, choice)
        candidate = torch.cat((ci[anchor], far), dim=1)
        remainder = counts-1-cv[anchor].sum(dim=1)
        weight = torch.cat((cv[anchor].double(), (remainder.double()/32)[:, None].expand(-1, 32)), dim=1)
        label = torch.cat((cl[anchor].double(), torch.zeros((batch, 32), dtype=torch.float64, device='cuda')), dim=1)
        optimizer.zero_grad(set_to_none=True)
        q = decode(base[anchor], delta[anchor], lower[anchor], upper[anchor], scale_t[anchor], radius)
        other = decode(base[candidate], delta[candidate], lower[candidate], upper[candidate], scale_t[candidate], radius)
        energy = ((q[:, None]-other).square().sum(dim=2)/scale_t[anchor, None].square()).clamp_min(1e-12).log()
        if arm == 'anneal':
            temperature = .1+.7*.5*(1+np.cos(np.pi*step/steps))
        else:
            temperature = float(arm[3:])
        occupancy = Occupancy.apply(energy, weight, temperature, 15)
        retrieval = -((occupancy*label).sum(dim=1)*importance).mean()/15
        movement = (((q-base[anchor])/scale_t[anchor, None]).square().mean(dim=1)*importance).mean()
        loss = retrieval+.01*movement
        loss.backward()
        torch.nn.utils.clip_grad_value_([delta], 4.)
        optimizer.param_groups[0]['lr'] = learning_rate*.5*(1+np.cos(np.pi*step/steps))
        optimizer.step()
        if step % refresh_interval == 0:
            assert torch.isfinite(delta).all()
            cardinality_error = float(abs((occupancy*weight).sum(dim=1)-15).max())
            assert cardinality_error < 1e-8
            trace.append(dict(step=step, temperature=temperature, retrieval=float(retrieval.detach()),
                movement=float(movement.detach()), cardinality_max_error=cardinality_error))
            print('CARDINALITY FIT', arm, step, trace[-1], flush=True)
    with torch.no_grad():
        result = decode(base, delta, lower, upper, scale_t, radius).cpu().numpy()
    assert np.isfinite(result).all() and np.all((result >= lo[owner]) & (result < hi[owner]))
    name = reg['fit_names'][panel][scheme]
    out = ROOT/'fits'/name
    out.mkdir()
    np.save(out/'coordinates.f64.npy', result)
    np.save(out/'local.f32.npy', result.astype(np.float32))
    displacement = np.linalg.norm(result-world, axis=1)/scale
    assert displacement.max() <= radius+1e-9
    audit = geo.audit(coarse_base, result)
    assert audit['finite'] and audit['ownership_violations'] == audit['outside_original_bounds'] == 0
    extra = {'coarse_parent': fit['coarse_parent']} if 'coarse_parent' in fit else {}
    write(out/'fit.json', dict(status='complete', name=name, parent=bind(fp), partition=fit['partition'],
        training_rows=len(owner), dimension=partition['dimension'], selection_roles=['all_evaluated_references','dev_queries'],
        fitted_rows=len(owner),reference_count=fit['reference_count'],query_count=4096,query_offset=fit['reference_count'],
        reference_role=fit['reference_role'],panel=panel,arm=scheme,
        mode='Joint transductive reference/query relayout; not independent unseen insertion',
        query_interactions=True,all_evaluated_queries_fitted=True,evaluation_truth_used=False,
        containment=audit, initial_coordinates_replayed_bitwise=True, candidate_refresh_interval=refresh_interval, **extra,
        coordinates=bind(out/'coordinates.f64.npy'), local=bind(out/'local.f32.npy'), engine='trustfermi_'+arm, displacement_cap_radius=radius,
        local_coordinates_are_world=True, steps=steps, seed=seed, trace=trace, candidate_refreshes=refreshes,
        source_graph=bind(graph_path), local_graph=bind(graph_path), source=bind(Path(__file__)),
        core=bind(Path(__file__).with_name('fermi_loss.py')), trust_core=bind(Path(__file__).with_name('fermi_trust.py')), registration=bind(rp),
        fixed_original_bounds=True, original_coordinates_at_zero_displacement_exact=True,
        displacement_over_initial_map15_radius_quantiles=np.quantile(displacement, [0, .5, .95, 1]).tolist(),
        surrogate='Expected15occupied candidates; exact near64plusretained source15,32uniform remainder samples weighted by remaining window population. Global source15denominator unchanged.',
        approximation='Candidate and finite-sample implicit-threshold surrogate; no unbiased-gradient claim. Hard-neighbor proposals refreshed at the recorded interval. Exact within-window source15 used as positives; these may include neighbors outside the global source15. Evaluation truth never used by optimizer. All query/reference points participate jointly.',
        optimizer='Adam cosine; gradient value clip4; initial-position penalty.01 and particle-specific radius cap',
        optimizer_parameters=parameters,batch_size=batch,
        anchor_sampling=scheme, uniform_probability_floor=.25, maximum_importance_weight=float(1/(len(owner)*probability.min())),
        sampling_core=bind(Path(__file__).with_name('importance_core.py')), sampling_qualification=bind(qualification_path),
        estimator_scope='Inverse probability weights preserve the conditional average per-anchor gradient before clipping and Adam transformation. No unbiased final-update or variance-reduction guarantee is claimed.',
        movement_scale='owner median' if scheme=='window' else 'point map15 radius clipped to[.25,4]timesowner median',
        anchor_passes=steps*batch/len(owner), inherited_updates=250,
        fit_seconds=time.monotonic()-t, elapsed_seconds=time.monotonic()-start, completed_utc=now()))
    print('CARDINALITY FIT COMPLETE', name, time.monotonic()-start, flush=True)


if __name__ == '__main__':
    run(*sys.argv[1:])
