"""H34 evaluation on unchanged H30 exposed-family placements and face choices."""
from .common import *
from . import parent_group_offsets as study
import numpy as np
import time
import sys

METRICS = ('fine_jump', 'parent_jump', 'owner_child_parent', 'alternate_child_parent',
    'owner_overview', 'alternate_overview', 'owner_parent_overview', 'alternate_parent_overview',
    'owner_movement_from_rigid', 'alternate_movement_from_rigid', 'fine_minus_parent_jump_vector')


def analyze(ds):
    start = time.monotonic()
    r = study.registry()
    inp, out = r['inputs'][ds], study.directory(ds)
    if not (out/'fit.json').exists():
        study.unresolved(out, 'seams.json', 'No valid group translations after the bounded attempt')
        return
    fit = read(out/'fit.json')
    offsets = dict(np.load(checked(fit['offsets'])))
    a = dict(np.load(checked(inp['seam_projection_arrays'])))
    with np.load(checked(inp['roles'])) as roles:
        a['families'] = study.seam_execution.canonical_families(a, roles)
    old = np.load(checked(inp['seam_measurements']))
    assert np.array_equal(a['query_ids'], old['query_ids']) and np.array_equal(a['owner'], old['owner'])
    assert np.array_equal(a['families'], old['families'])
    with np.load(checked(inp['fine_arrays'])) as b:
        ft = {k:b['alignment_'+k] for k in ('rotation', 'scale', 'translation')}
    with np.load(checked(inp['coarse_arrays'])) as b:
        pt = {k:b['alignment_'+k] for k in ('rotation', 'scale', 'translation')}
    rigid = dict(np.load(checked(inp['rigid_frames'])))
    owner = a['owner']
    aligned = study.prior.fine.fine.apply_transform(a['fine_owner'], owner, ft)
    own = study.frames.apply(aligned, owner, rigid)
    parent = study.prior.fine.fine.apply_transform(a['parent_owner'], owner//4, pt).astype(np.float64)
    roots = np.c_[a['roots'], np.zeros(len(own), np.float32)].astype(np.float64)
    rms = float(fit['root_rms'])
    arrays = dict(query_ids=a['query_ids'], families=a['families'], owner=owner)
    results = []
    checks = []
    for kind in study.prior.KINDS:
        alternate = a[kind+'_alternate']
        ix = np.flatnonzero(alternate >= 0)
        assert np.array_equal(ix, old[kind+'_indices'])
        if len(ix) < 30:
            results.append(dict(kind=kind, scientific_status='unresolved', eligible_queries=len(ix),
                total_queries=len(own), reason='Fewer than30 eligible query families'))
            continue
        labels = alternate[ix]
        alt_aligned = study.prior.fine.fine.apply_transform(a['fine_'+kind][ix], labels, ft)
        alt = study.frames.apply(alt_aligned, labels, rigid)
        alt_parent = study.prior.fine.fine.apply_transform(a['parent_'+kind][ix], labels//4, pt).astype(np.float64)
        distance = a[kind+'_face_distance'][ix]/rms
        families = a['families'][ix]
        low, high = np.quantile(distance, [.25, .75])
        cohorts = dict(all=np.arange(len(ix)), original_source_boundary=np.flatnonzero(a['boundary'][ix]),
            original_source_interior=np.flatnonzero(~a['boundary'][ix]), overview_boundary=np.flatnonzero(a['overview_boundary'][ix]),
            overview_interior=np.flatnonzero(~a['overview_boundary'][ix]), nearest_face_quartile=np.flatnonzero(distance<=low),
            farthest_face_quartile=np.flatnonzero(distance>=high))
        cohorts.update({f'parent_{i}':np.flatnonzero(owner[ix]//4==i) for i in range(16)})
        arms, baseline = [], None
        for arm in ('baseline', *study.ARMS):
            t = np.zeros((16, 3)) if arm=='baseline' else offsets[arm]
            z, other = study.apply(own[ix], owner[ix]//4, t), study.apply(alt, labels//4, t)
            p, op = study.apply(parent[ix], owner[ix]//4, t), study.apply(alt_parent, labels//4, t)
            residual = (z-p)-(other-op)
            assert np.allclose(z-other, p-op+residual, atol=1e-12, rtol=1e-12)
            error = max(float(np.abs((z-p)-(own[ix]-parent[ix])).max()),
                float(np.abs((other-op)-(alt-alt_parent)).max()))
            assert error < 1e-12
            if kind == 'within_parent':
                assert np.allclose(z-other, own[ix]-alt, atol=1e-12, rtol=0)
                assert np.array_equal(p, op)
            for request in (np.arange(min(32,len(ix))-1, -1, -1), np.array([0]), np.array([0, 1, 0])):
                assert np.array_equal(z[request], study.apply(own[ix][request], owner[ix][request]//4, t))
            values = np.stack([np.linalg.norm(v, axis=1) for v in (z-other, p-op, z-p, other-op,
                z-roots[ix], other-roots[ix], p-roots[ix], op-roots[ix], z-own[ix], other-alt, residual)], axis=1)/rms
            if arm == 'baseline':
                baseline = values.copy()
                assert np.array_equal(values[:, :6], old[kind+'_rigid'][:, :6])
                assert np.array_equal(values[:, 10], old[kind+'_rigid'][:, 8])
            arrays[kind+'_'+arm] = values
            checks.append(dict(kind=kind, arm=arm, max_child_parent_vector_error=error))
            arms.append(dict(arm=arm, groups=study.frames.summarize(values, families, cohorts),
                paired_change_groups=study.frames.summarize(values-baseline, families, cohorts),
                descriptive_fine_jump_thresholds=[.05, .1, .25, .5, 1.],
                fraction_above_threshold=[float(np.mean(values[:, 0]>v)) for v in (.05,.1,.25,.5,1.)]))
        arrays[kind+'_indices'], arrays[kind+'_alternate'], arrays[kind+'_face_distance_rms'] = ix, labels, distance
        pair_counts = [dict(owner=int(i), alternate=int(j), queries=int(np.sum((owner[ix]==i)&(labels==j))))
            for i,j in sorted(set(zip(owner[ix].tolist(),labels.tolist())))]
        results.append(dict(kind=kind, scientific_status='complete', eligible_queries=len(ix), total_queries=len(own),
            eligible_fraction=len(ix)/len(own), pair_counts=pair_counts, near_far_quartile_cutoffs_rms=[float(low), float(high)],
            arms=arms, fine_minus_parent=study.frames.summarize(arrays[kind+'_fine']-arrays[kind+'_parent'], families, cohorts)))
    path = out/'measurements.npz'
    np.savez_compressed(path, **arrays)
    with np.load(path) as loaded:
        assert all(np.array_equal(loaded[k], v) for k,v in arrays.items())
    for b in inp.values():
        checked(b)
    immutable(out/'seams.json', dict(status='complete', scientific_status='complete' if all(v['scientific_status']=='complete' for v in results) else 'partial',
        registration=bind(study.REG), dataset=ds, fit=bind(out/'fit.json'), parent_result=inp['seam_result'],
        per_query=bind(path), root_rms=rms, metric_order=METRICS, adjacency_classes=results,
        preservation_checks=checks, exact_H30_rigid_baseline=True,
        validity='Qualified group solver; frozen training-only boundary roster; baselineH30 metrics and exposed query pairing exact. Request/reload invariance and parent-child preservation checked. Raw chart coordinates and retrieval inputs unchanged.',
        mechanism='Whole parent groups translated using parent or fine boundary targets; within-parent and child-parent differences preserved. Cross-parent differences and overview placement may change. Training variance/cycle decomposition bounds only this translation class.',
        utility='Full conditional means/tails, eligibility, original and face-distance cohorts, parent groups and version movement. All existingH24 raw-owner quality/coverage/density profiles remain the same artifacts; display transforms are excluded from lookup.',
        uncertainty='Conditional2000family intervals on fixed maps and the same exposed1024families. Training equal-face weighting differs from evaluation query weighting. No fit/draw or simultaneous inference.',
        limits='One nearest face per class/query, not all pairs, a continuous seam guarantee, production navigation, mixed-chart lookup or learned sharing across scales.',
        promotion='Not assessed', elapsed_seconds=time.monotonic()-start, completed_utc=now()))


if __name__ == '__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
