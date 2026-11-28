"""H30 analysis with selected family metadata; numerical formulas unchanged."""
from .common import *
from . import cross_parent_seams as science, cross_parent_seams_execution_v2 as execution
from .cross_parent_seams import fine, frames, KINDS, ARMS, METRICS
import numpy as np
import time
REG, directory, registry = execution.REG, execution.directory, execution.registry


def unresolved(out, name, reason):
    immutable(out/name, dict(status='complete', scientific_status='unresolved',
        registration=bind(REG), reason=reason, completed_utc=now()))


def analyze(ds):
    start = time.monotonic()
    r = registry()
    out = directory(ds)
    out.mkdir(parents=True, exist_ok=True)
    original_out = science.directory(ds)
    out.mkdir(parents=True,exist_ok=True)
    if not (original_out/'projection.json').exists():
        unresolved(out,'seams.json','No valid placement after bounded attempt; other dataset independent')
        return
    inp = r['inputs'][ds]
    v = read(original_out/'projection.json')
    a = dict(np.load(checked(v['arrays'])))
    with np.load(checked(inp['roles'])) as roles:
        a['families'] = execution.canonical_families(a, roles)
    with np.load(checked(inp['fine_arrays'])) as b:
        ft = {key:b['alignment_'+key] for key in ('rotation','scale','translation')}
    with np.load(checked(inp['coarse_arrays'])) as b:
        pt = {key:b['alignment_'+key] for key in ('rotation','scale','translation')}
    ts = {arm:dict(np.load(checked(inp[arm+'_frames']))) for arm in ('rigid','similarity')}
    rms = float(read(checked(inp['parent_frame_result']))['root_rms'])
    assert rms > 0
    own = fine.fine.apply_transform(a['fine_owner'],a['owner'],ft)
    parent = fine.fine.apply_transform(a['parent_owner'],a['owner']//4,pt)
    roots = np.c_[a['roots'],np.zeros(len(own),np.float32)].astype(np.float64)
    outputs,arrays = [],dict(query_ids=a['query_ids'],families=a['families'],owner=a['owner'])
    for kind in KINDS:
        alternate = a[kind+'_alternate']
        ix = np.flatnonzero(alternate >= 0)
        if len(ix) < 30:
            outputs.append(dict(kind=kind,scientific_status='unresolved',eligible_queries=len(ix),
                total_queries=len(own),eligible_fraction=len(ix)/len(own),
                reason='Fewer than30 eligible query families; no mean interval admitted'))
            continue
        labels = alternate[ix]
        alt = fine.fine.apply_transform(a['fine_'+kind][ix],labels,ft)
        alt_parent = fine.fine.apply_transform(a['parent_'+kind][ix],labels//4,pt).astype(np.float64)
        own_parent = parent[ix].astype(np.float64)
        face_distance = a[kind+'_face_distance'][ix]/rms
        families = a['families'][ix]
        low,high = np.quantile(face_distance,[.25,.75])
        cohorts = dict(all=np.arange(len(ix)),original_source_boundary=np.flatnonzero(a['boundary'][ix]),
            original_source_interior=np.flatnonzero(~a['boundary'][ix]),overview_boundary=np.flatnonzero(a['overview_boundary'][ix]),
            overview_interior=np.flatnonzero(~a['overview_boundary'][ix]),nearest_face_quartile=np.flatnonzero(face_distance<=low),
            farthest_face_quartile=np.flatnonzero(face_distance>=high))
        cohorts.update({f'parent_{i}':np.flatnonzero(a['owner'][ix]//4==i) for i in range(16)})
        arms,baseline = [],None
        for arm in ARMS:
            z = own[ix].astype(np.float64) if arm=='overview' else frames.apply(own[ix],a['owner'][ix],ts[arm])
            other = alt.astype(np.float64) if arm=='overview' else frames.apply(alt,labels,ts[arm])
            child_jump,parent_jump = z-other,own_parent-alt_parent
            residual = (z-own_parent)-(other-alt_parent)
            assert np.allclose(child_jump,parent_jump+residual,atol=1e-12,rtol=1e-12)
            values = np.stack([np.linalg.norm(value,axis=1) for value in (child_jump,parent_jump,
                z-own_parent,other-alt_parent,z-roots[ix],other-roots[ix],z-own[ix],other-alt,residual)],axis=1)/rms
            if arm=='overview':
                baseline = values.copy()
            arrays[kind+'_'+arm] = values
            arms.append(dict(arm=arm,groups=frames.summarize(values,families,cohorts),
                paired_change_groups=frames.summarize(values-baseline,families,cohorts),
                descriptive_jump_thresholds=[.05,.1,.25,.5,1.],
                fraction_above_threshold=[float(np.mean(values[:,0]>t)) for t in (.05,.1,.25,.5,1.)]))
        arrays[kind+'_indices'],arrays[kind+'_alternate'],arrays[kind+'_face_distance_rms'] = ix,labels,face_distance
        arrays[kind+'_similarity_minus_rigid'] = arrays[kind+'_similarity']-arrays[kind+'_rigid']
        pair_counts = []
        for source_label,other_label in sorted(set(zip(a['owner'][ix].tolist(),labels.tolist()))):
            pair_counts.append(dict(owner=source_label,alternate=other_label,
                queries=int(np.sum((a['owner'][ix]==source_label)&(labels==other_label)))))
        outputs.append(dict(kind=kind,scientific_status='complete',eligible_queries=len(ix),total_queries=len(own),eligible_fraction=len(ix)/len(own),
            pair_counts=pair_counts,face_distance_quantile_levels=[0,.1,.25,.5,.75,.9,.99,1],
            face_distance_quantiles_rms=np.quantile(face_distance,[0,.1,.25,.5,.75,.9,.99,1]).tolist(),
            near_far_quartile_cutoffs_rms=[float(low),float(high)],arms=arms,
            similarity_minus_rigid=frames.summarize(arrays[kind+'_similarity_minus_rigid'],families,cohorts)))
    path = out/'measurements.npz'
    np.savez_compressed(path,**arrays)
    old = dict(np.load(checked(read(original_out/'seams.json')['per_query'])))
    assert set(old) == set(arrays)
    assert all(np.array_equal(old[k], arrays[k]) for k in arrays if k != 'families')
    assert len(arrays['families']) == len(arrays['query_ids']) == 1024
    immutable(out/'identity-repair.json', dict(status='complete', registration=bind(REG),
        original=bind(original_out/'seams.json'), corrected_arrays=bind(path),
        every_nonfamily_array_exact=True, corrected_family_labels_match_selected_query_ids=True,
        original_and_corrected_all_unique=True,
        scope='All per-query measurements, eligibility, cohort membership, means and quantiles are unchanged. Family labels and deterministic bootstrap ordering corrected; intervals recomputed with the same2000draw formula and seed.', completed_utc=now()))
    immutable(out/'seams.json',dict(status='complete',scientific_status='complete' if all(c['scientific_status']=='complete' for c in outputs) else 'partial',registration=bind(REG),dataset=ds,
        projection=bind(original_out/'projection.json'),per_query=bind(path),parent_frame_result=inp['parent_frame_result'],
        root_rms=rms,metric_order=METRICS,adjacency_classes=outputs,
        validity='Qualified exact face adjacency and deterministic nearest-face/label selection; inherited qualified insertion; owner and parent coordinates reproduce frozen snapshots exactly; query ordering/reload and all input identities checked.',
        mechanism='Frozen parent-aligned frames evaluated separately on within-parent and cross-parent adjacent charts. Parent jump and child-parent vector residual distinguish alignment to different parent locations from within-parent disagreement; norm components are not additive causal effects.',
        utility='Full conditional means/tails, geometric-proximity and original cohorts; thresholds are descriptive, not acceptance gates. Owner-window lookup and its full H24 quality profile remain unchanged.',
        uncertainty='Conditional2000family intervals for the same exposed1024query families and fixed fits; eligibility is reported separately. No fit/draw variability or simultaneous inference.',
        limits='One nearest shared-face neighbor per class/query, not all adjacent chart pairs. Same-point off-owner projection is a discrepancy diagnostic, not an observed traversal, continuous-path limit, natural semantic boundary or production interface guarantee. No new frame/native fit or learned-scale sharing.',
        promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))
