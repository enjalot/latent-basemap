"""H30: fixed display frames across actual fine-chart face adjacencies."""
from .common import *
from . import finer_support as fine, local_support as coarse, hierarchical_frames as frames
import numpy as np
import time
import sys

REG = ROOT/'registrations/hierarchy-cross-parent-seams-v1.json'
QUAL = ROOT/'reports/hierarchy-cross-parent-seams-qualification-v1.json'
ENROLLED = ROOT/'audits/hierarchy-cross-parent-seams-enrollment-v1.json'
EXPERIMENT = 'UC-B2-H30-cross-parent-seams-v1'
KINDS = ('within_parent', 'cross_parent')
ARMS = ('overview', 'rigid', 'similarity')
METRICS = ('fine_jump', 'parent_jump', 'owner_child_parent', 'alternate_child_parent',
    'owner_overview', 'alternate_overview', 'owner_version', 'alternate_version',
    'fine_minus_parent_jump_vector')


def directory(ds):
    return ROOT/'hierarchy'/ds/'cross-parent-seams-v1'


def registry():
    r = read(REG)
    for b in r['sources']:
        checked(b)
    return r


def adjacency(lower, upper):
    """Positive-length shared faces only; corner contacts are not adjacent."""
    lower, upper = np.asarray(lower, np.float64), np.asarray(upper, np.float64)
    assert lower.shape == upper.shape and lower.shape[1] == 2
    assert np.all(lower < upper) and not np.isnan(lower).any() and not np.isnan(upper).any()
    result = []
    for i in range(len(lower)):
        for j in range(i+1, len(lower)):
            for axis in (0, 1):
                if upper[i, axis] == lower[j, axis]:
                    face = upper[i, axis]
                elif upper[j, axis] == lower[i, axis]:
                    face = upper[j, axis]
                else:
                    continue
                other = 1-axis
                low, high = max(lower[i, other], lower[j, other]), min(upper[i, other], upper[j, other])
                if np.isfinite(face) and low < high:
                    result.extend([(i, j, axis, float(face), float(low), float(high)),
                        (j, i, axis, float(face), float(low), float(high))])
    return result


def choose(points, owner, edges, kind):
    assert kind in KINDS
    points, owner = np.asarray(points, np.float64), np.asarray(owner)
    alternate = np.full(len(points), -1, np.int64)
    distance = np.full(len(points), np.inf, np.float64)
    for row, (q, label) in enumerate(zip(points, owner)):
        candidates = []
        for a, b, axis, face, low, high in edges:
            if a != label or ((a//4 != b//4) != (kind == 'cross_parent')):
                continue
            off = q[1-axis]-np.clip(q[1-axis], low, high)
            squared = (q[axis]-face)**2+off**2
            candidates.append((float(squared), b))
        if candidates:
            squared, b = min(candidates)
            alternate[row], distance[row] = b, np.sqrt(squared)
    return alternate, distance


def qualify():
    start = time.monotonic()
    r = registry()
    for b in r['inherited_qualifications']:
        assert read(checked(b))['status'] == 'passed'
    lower = np.asarray([(i, j) for j in range(4) for i in range(4)], np.float64)
    upper = lower+1
    edges = adjacency(lower, upper)
    expected = {(i, j) for i in range(16) for j in range(16)
        if abs(i%4-j%4)+abs(i//4-j//4) == 1}
    assert {(a,b) for a,b,*_ in edges} == expected and len(edges) == 48
    points, owner = lower+.5, np.arange(16)
    for kind in KINDS:
        alternate, distance = choose(points, owner, edges, kind)
        for i in range(16):
            candidates = sorted(j for a,j in expected if a == i
                and ((a//4 != j//4) == (kind == 'cross_parent')))
            assert alternate[i] == min(candidates) and distance[i] == .5
        ix = np.r_[15:0:-1, 0, 7, 7]
        a,d = choose(points[ix], owner[ix], edges, kind)
        assert np.array_equal(a, alternate[ix]) and np.array_equal(d, distance[ix])
        # Moving exactly onto a face gives zero distance without changing tie rules.
        q = points[[5]].copy()
        q[0, 1 if kind == 'cross_parent' else 0] = 1.
        a,d = choose(q, owner[[5]], edges, kind)
        assert a[0] == (1 if kind == 'cross_parent' else 4) and d[0] == 0
    lo = np.array([[-np.inf,-np.inf],[0,-np.inf],[0,1],[1,1]])
    hi = np.array([[0,np.inf],[np.inf,1],[1,np.inf],[np.inf,np.inf]])
    e = adjacency(lo, hi)
    pairs = {(a,b) for a,b,*_ in e if a < b}
    assert pairs == {(0,1),(0,2),(1,2),(1,3),(2,3)}
    a,d = choose([[-2.,3.]], [0], e, 'within_parent')
    assert a[0] == 2 and d[0] == 2.
    a,d = choose([[.5,.5]], [1], e, 'cross_parent')
    assert a[0] == -1 and np.isinf(d[0])
    immutable(QUAL,dict(status='passed',registration=bind(REG),
        grid_all48_directed_faces=True, corner_contacts_excluded=True,
        unbounded_t_junction_fixture=True, stable_label_ties=True,
        no_eligible_neighbor_explicit=True, singleton_reorder_duplicate_exact=True,
        inherited_qualifications=r['inherited_qualifications'],
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def unresolved(out, name, reason):
    immutable(out/name,dict(status='complete',scientific_status='unresolved',
        registration=bind(REG),reason=reason,completed_utc=now()))


def project(ds):
    start = time.monotonic()
    r = registry()
    out = directory(ds)
    out.mkdir(parents=True,exist_ok=True)
    if not QUAL.exists() or read(QUAL)['status'] != 'passed':
        unresolved(out,'projection-attempt.json','Adjacency qualification did not pass')
        return
    inp = r['inputs'][ds]
    for b in inp.values():
        checked(b)
    fr,_,pre,state,source,support,x,_ = fine.source_state(ds)
    assert pre['state'] == inp['fine_state'] and pre['roles'] == inp['roles']
    with np.load(inp['roles']['path']) as a:
        selected, ids, families = a['selected_positions'], a['query_ids'], a['query_families']
    with np.load(inp['root_arrays']['path']) as a:
        roots = a['queries_global'][selected]
    with np.load(inp['fine_profile_arrays']['path']) as a:
        assert np.array_equal(a['query_ids'],ids[selected]) and np.array_equal(a['query_families'],families[selected])
        boundary, overview_boundary = a['boundary'],a['overview_boundary']
    q,pos,_ = fine.atlas.query_pack(ds,fine.atlas.registry())
    assert np.array_equal(q['ids'][pos],ids)
    qx,qi = q['vectors'][pos][selected],ids[selected]
    owner = state['query_owner'][selected]
    assert np.array_equal(fine.spatial.route(roots,state,6)-64,owner)
    edges = adjacency(state['lower'][64:128],state['upper'][64:128])
    choices = {kind:choose(roots,owner,edges,kind) for kind in KINDS}
    layout = np.load(inp['fine_coordinates']['path'])
    parent_layout = np.load(inp['coarse_coordinates']['path'])
    with np.load(inp['coarse_state']['path']) as a:
        parent_owner,parent_candidates = a['training_owner'],a['negative_candidates']
        assert np.array_equal(parent_owner,state['training_owner']//4)
    cr = coarse.registry()
    assert cr['kernel'] == fr['kernel']

    def request(ix):
        result = {}
        result['fine_owner'] = fine.place(x,support.ids,layout,state['training_owner'],qx[ix],qi[ix],owner[ix],state['negative_candidates'],fr)[0]
        result['parent_owner'] = coarse.place(x,support.ids,parent_layout,parent_owner,qx[ix],qi[ix],owner[ix]//4,parent_candidates,cr)[0]
        for kind,(alternate,_) in choices.items():
            eligible = alternate[ix] >= 0
            fine_z,parent_z = np.full((len(ix),3),np.nan,np.float32),np.full((len(ix),3),np.nan,np.float32)
            if eligible.any():
                at = ix[eligible]
                fine_z[eligible] = fine.place(x,support.ids,layout,state['training_owner'],qx[at],qi[at],alternate[at],state['negative_candidates'],fr)[0]
                if kind == 'within_parent':
                    parent_z[eligible] = result['parent_owner'][eligible]
                else:
                    parent_z[eligible] = coarse.place(x,support.ids,parent_layout,parent_owner,qx[at],qi[at],alternate[at]//4,parent_candidates,cr)[0]
            result['fine_'+kind],result['parent_'+kind] = fine_z,parent_z
        return result

    pilot = np.arange(min(64,len(qi)))
    tick = time.monotonic()
    request(pilot)
    cold = time.monotonic()-tick
    tick = time.monotonic()
    request(pilot)
    warm = time.monotonic()-tick
    forecast = 4*warm*len(qi)/len(pilot)+60
    admitted = forecast < 300-(time.monotonic()-start)
    immutable(out/'projection-cost.json',dict(status='admitted' if admitted else 'resource_limited',
        cold_seconds=cold,warm_seconds=warm,forecast_remaining_seconds=forecast,bound_seconds=300,
        formula='4*warm64 both adjacency classes and owner/parent controls *1024/64 +60; all reads/pilots charged',created_utc=now()))
    if not admitted:
        source.close()
        unresolved(out,'projection-attempt.json','Registered placement cost gate')
        return
    tick = time.monotonic()
    values = request(np.arange(len(qi)))
    placement_seconds = time.monotonic()-tick
    with np.load(inp['fine_arrays']['path']) as a:
        assert np.array_equal(values['fine_owner'],a['queries_dense'][selected])
    with np.load(inp['coarse_arrays']['path']) as a:
        assert np.array_equal(values['parent_owner'],a['queries_dense'][selected])
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        got = request(ix)
        for key in values:
            assert np.array_equal(got[key],values[key][ix],equal_nan=True)
    arrays = dict(values,query_ids=qi,families=families,owner=owner,roots=roots,
        selected_positions=selected,boundary=boundary,overview_boundary=overview_boundary)
    for kind,(alternate,distance) in choices.items():
        arrays[kind+'_alternate'],arrays[kind+'_face_distance'] = alternate,distance
    path = out/'projection.npz'
    np.savez_compressed(path,**arrays)
    with np.load(path) as a:
        for key in arrays:
            assert np.array_equal(a[key],arrays[key],equal_nan=True)
    for key in ('fine_state','coarse_state','fine_coordinates','coarse_coordinates','rigid_frames','similarity_frames'):
        checked(inp[key])
    immutable(out/'projection.json',dict(status='complete',registration=bind(REG),dataset=ds,
        arrays=bind(path),qualified_adjacency=bind(QUAL),directed_face_edges=len(edges),
        face_pairs=[dict(owner=a,alternate=b,axis=ax,face=face) for a,b,ax,face,_,_ in edges if a<b],
        selected_query_rows=len(qi),owner_and_parent_raw_coordinates_exact=True,
        singleton_reverse_duplicate_reload_exact=True,frozen_input_identities_unchanged=True,
        placement_seconds=placement_seconds,source_pca_verified_rows=source.verified_rows,
        scope='Same exposed query in owner and nearest face-adjacent alternate charts; no reference insertion, refit, quality rescore or natural navigation path.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    immutable(out/'projection-attempt.json',dict(status='complete',scientific_status='complete',
        registration=bind(REG),projection=bind(out/'projection.json'),completed_utc=now()))
    source.close()


def analyze(ds):
    start = time.monotonic()
    r = registry()
    out = directory(ds)
    out.mkdir(parents=True,exist_ok=True)
    if not (out/'projection.json').exists():
        unresolved(out,'seams.json','No valid placement after bounded attempt; other dataset independent')
        return
    inp = r['inputs'][ds]
    v = read(out/'projection.json')
    a = np.load(checked(v['arrays']))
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
    immutable(out/'seams.json',dict(status='complete',scientific_status='complete' if all(c['scientific_status']=='complete' for c in outputs) else 'partial',registration=bind(REG),dataset=ds,
        projection=bind(out/'projection.json'),per_query=bind(path),parent_frame_result=inp['parent_frame_result'],
        root_rms=rms,metric_order=METRICS,adjacency_classes=outputs,
        validity='Qualified exact face adjacency and deterministic nearest-face/label selection; inherited qualified insertion; owner and parent coordinates reproduce frozen snapshots exactly; query ordering/reload and all input identities checked.',
        mechanism='Frozen parent-aligned frames evaluated separately on within-parent and cross-parent adjacent charts. Parent jump and child-parent vector residual distinguish alignment to different parent locations from within-parent disagreement; norm components are not additive causal effects.',
        utility='Full conditional means/tails, geometric-proximity and original cohorts; thresholds are descriptive, not acceptance gates. Owner-window lookup and its full H24 quality profile remain unchanged.',
        uncertainty='Conditional2000family intervals for the same exposed1024query families and fixed fits; eligibility is reported separately. No fit/draw variability or simultaneous inference.',
        limits='One nearest shared-face neighbor per class/query, not all adjacent chart pairs. Same-point off-owner projection is a discrepancy diagnostic, not an observed traversal, continuous-path limit, natural semantic boundary or production interface guarantee. No new frame/native fit or learned-scale sharing.',
        promotion='Not assessed',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


if __name__=='__main__':
    globals()[sys.argv[1]](*sys.argv[2:])
