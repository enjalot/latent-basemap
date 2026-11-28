"""H45: matched global/window quality using retained one-million maps."""
from .common import *
from . import finer_atlas_evaluate as exact
from . import chart_piecewise as charts
from .hierarchy_score_ids_v3 import canonical_subtruth
from .window_population_evaluate import groups, add_metadata, pair, feature_names
from .hierarchy_seams import features
from experiments.universality_capacity_20261028 import profiles, observed_training, sources
from experiments.benchmark_20261019 import metrics, truth
import numpy as np
import sys
import time

REG=ROOT/'registrations/hierarchy-global-window-bridge-v1.json'
QUAL=ROOT/'reports/hierarchy-global-window-bridge-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-global-window-bridge-enrollment-v1.json'
EXPERIMENT='UC-B2-H45-global-window-bridge-v1'
CELLS=('global_all','global_16','global_64')


def directory(ds): return ROOT/'hierarchy'/ds/'global-window-bridge-v1'


def registry():
    r=read(REG)
    for binding in r['sources']: checked(binding)
    return r


def qualify():
    registry();rng=np.random.default_rng(301045);records=[]
    for kind in ('random','all_tied'):
        ri=(rng.permutation(2048)*17+5).astype(np.int64);qi=ri[:64]
        x=rng.normal(size=(2048,19)).astype(np.float32);rm=rng.normal(size=(2048,3)).astype(np.float32)
        if kind=='all_tied':rm[:]=0
        qm=rm[:64];tr=truth.build_truth(x[:64],x,qi,ri,'cosine');saved={}
        for count in (1,16,64):
            ro=np.arange(len(ri))%count;qo=ro[:64]
            v=exact.partitioned_score(qm,rm,qi,ri,tr,qo,ro)
            oracle=exact.independent_oracle(qm,rm,qi,ri,tr,qo,ro,v)
            if count==1:
                dense=metrics.score_exact(qm,rm,qi,ri,tr,scaled_fractions=(.0001,.001,.01))
                for key in ('recall','coverage','rank_strictly_closer','rank_tie_count'):assert np.array_equal(v[key],dense[key]),key
                assert np.allclose(v['coverage'],1,rtol=0,atol=2e-15)
            saved[count]=v;records.append(dict(kind=kind,windows=count,oracle=oracle))
        for count in (16,64):
            assert np.all(saved[count]['coverage']<=saved[1]['coverage'])
            valid=saved[count]['rank_strictly_closer']>=0
            assert np.all(saved[count]['rank_strictly_closer'][valid]<=saved[1]['rank_strictly_closer'][valid])
    immutable(QUAL,dict(status='passed',registration=bind(REG),fixtures=records,
        unrestricted_dense_equivalence=True,visibility_preserves_target_identity_and_reduces_retained_ranks=True,completed_utc=now()))


def score(ds,cell):
    start=time.monotonic();r=registry();assert cell in CELLS and read(QUAL)['status']=='passed'
    out=directory(ds);out.mkdir(parents=True,exist_ok=True);inp=r['inputs'][ds]
    pre=read(checked(inp['support_prepare']));role=np.load(checked(pre['roles']));selected=role['selected_positions']
    coarse=np.load(checked(read(checked(inp['root_projection']))['arrays']));fine=np.load(checked(inp['fine_state']))
    cohort=np.load(checked(read(checked(inp['cohort_projection']))['arrays']))
    pr=read(checked(inp['global_projection']));model=pr['models']['650874'];ev=read(checked(pr['evaluation']));q=np.load(checked(ev['queries']))
    assert np.array_equal(q['ids'][role['query_positions']],role['query_ids'])
    qm=np.load(checked(model['coordinates']['queries']))[role['query_positions']]
    rm=np.load(checked(model['coordinates']['reference_clean']),mmap_mode='r')
    assert rm.shape==(1000000,3)
    qi=np.asarray(role['query_ids'],np.int64);ri=np.asarray(role['reference_ids'][:1000000],np.int64)
    tp=checked(inp['truth']);tr=observed_training.load_truth(tp.parent)
    assert tr['query_ids_sha256']==truth.array_sha256(qi) and tr['reference_ids_sha256']==truth.array_sha256(ri)
    if cell=='global_all':qo,ro=np.zeros(len(qi),np.uint8),np.zeros(len(ri),np.uint8)
    elif cell=='global_16':qo,ro=coarse['query_owner'],coarse['reference_owner'][:1000000]
    else:qo,ro=fine['query_owner'],fine['reference_owner'][:1000000]
    cal=np.arange(4096,5120);witness=np.array([cal[fine['query_owner'][cal]==i][0] for i in range(64)],np.int64)
    pilot=np.unique(np.r_[np.arange(4096,4352),witness]);tick=time.monotonic()
    vcal=exact.partitioned_score(qm[pilot],rm,qi[pilot],ri,canonical_subtruth(tr,pilot,qi[pilot]),qo[pilot],ro)
    elapsed=time.monotonic()-tick;lookup=np.searchsorted(pilot,witness)
    oracle=exact.independent_oracle(qm[witness],rm,qi[witness],ri,canonical_subtruth(tr,witness,qi[witness]),qo[witness],ro,profiles.subset(vcal,lookup))
    forecast=4*elapsed*len(selected)/len(pilot)+60;bound=900 if cell=='global_all' else 600
    immutable(out/(cell+'-cost.json'),dict(status='admitted' if forecast<bound-(time.monotonic()-start) else 'resource_limited',
        registration=bind(REG),pilot_rows=len(pilot),pilot_seconds=elapsed,forecast_remaining_seconds=forecast,bound_seconds=bound,
        formula='4*calibration rank seconds*1024/pilot rows+60; compare with remaining stage bound after dense oracles',oracle=oracle,created_utc=now()))
    assert forecast<bound-(time.monotonic()-start),'Original registered score cost gate'
    sub=canonical_subtruth(tr,selected,qi[selected]);tick=time.monotonic()
    v=exact.partitioned_score(qm[selected],rm,qi[selected],ri,sub,qo[selected],ro);rank_seconds=time.monotonic()-tick
    source=sources.Source(ds);reference=source.role('reference_clean',1000000);assert np.array_equal(reference.ids,ri)
    top=v['map_top15_reference_positions'];assert (top>=0).all();unique,inv=np.unique(top,return_inverse=True);x=reference[unique];lookup=inv.reshape(top.shape)
    excess=np.empty(top.shape,np.float64)
    for i in range(len(selected)):
        d=truth.source_distances(q['vectors'][role['query_positions'][selected[i]]],x[lookup[i]],'cosine')
        excess[i]=np.maximum(np.asarray(d,np.float64)-float(sub['cutoff'][i]),0)
    v.update(top15_source_distance_excess=excess,inverse_budget=profiles.inverse_budgets(v));add_metadata(v,role,selected,cohort)
    v['routing_owner']=qo[selected]
    if cell=='global_all':assert np.allclose(v['coverage'],1,rtol=0,atol=2e-15)
    inherited={name:dict(np.load(checked(read(checked(binding))['per_query']))) for name,binding in inp['native_profiles'].items()}
    for name,a in inherited.items():pair(v,a,same_coverage=False)
    if cell!='global_all':
        a=inherited['native_'+cell.split('_')[-1]]
        assert np.array_equal(v['coverage'],a['coverage']) and np.array_equal(v['eligible_reference_count'],a['eligible_reference_count'])
    density=[]
    for label in np.unique(ro):
        z=np.asarray(rm[ro==label],np.float64);_,counts=np.unique(z,axis=0,return_counts=True)
        density.append(dict(window=int(label),rows=len(z),rms_radius=float(np.sqrt(np.square(z-z.mean(0)).sum(1).mean())),
            unique_coordinates=len(counts),collision_rows=int(counts[counts>1].sum()),largest_collision=int(counts.max())))
    path=out/(cell+'.npz');np.savez_compressed(path,**{k:a for k,a in v.items() if isinstance(a,np.ndarray)})
    immutable(out/(cell+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,cell=cell,queries=len(selected),references=1000000,
        global_projection=inp['global_projection'],native_profiles=inp['native_profiles'],truth_manifest=inp['truth'],per_query=bind(path),groups=groups(v),density=density,
        calibration_oracle=oracle,rank_seconds=rank_seconds,source_pca_verified_rows=source.verified_rows,
        arithmetic='Retained canonical GPU-FP32 global coordinates, exact float64 map-rank evaluation. This does not recreate the separately evaluated CPU full-population arithmetic.',
        validity='Exact query, family, reference and flattened truth identities shared with both native controls; eligibility matches for restricted pairs.',
        mechanism='Global coordinate geometry stays fixed; only visible candidates change across the three new cells.',
        utility='All six budgets, zero/tails, coverage/excluded/missed mass, inverse budget, source excess, collisions and fixed source/overview cohorts.',
        uncertainty='Conditional exposed-family intervals, not fit robustness or population-transfer evidence.',promotion='Not assessed',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()));source.close()


def compare(ds):
    r=registry();out=directory(ds);paths={cell:out/(cell+'.json') for cell in CELLS}
    paths.update({k:checked(v) for k,v in r['inputs'][ds]['native_profiles'].items()})
    data={k:dict(np.load(checked(read(p)['per_query']))) for k,p in paths.items() if p.exists()}
    contrasts=[];missing=[]
    roster=[]
    for n in (16,64):
        roster.extend([(f'native_{n}_minus_global',f'native_{n}','global_all',True),
            (f'visibility_{n}',f'global_{n}','global_all',False),
            (f'local_geometry_bundle_{n}',f'native_{n}',f'global_{n}',False)])
    for name,after,before,primary in roster:
        if after not in data or before not in data:missing.append(name);continue
        a,b=data[before],data[after];pair(a,b,same_coverage=False);delta=features(b)-features(a);fam=b['query_families']
        cohorts=dict(all=np.arange(len(fam)),source_boundary=np.flatnonzero(b['boundary']),source_interior=np.flatnonzero(~b['boundary']),
            overview_boundary=np.flatnonzero(b['overview_boundary']),overview_interior=np.flatnonzero(~b['overview_boundary']))
        cohorts.update({f'overview_window_{i}':np.flatnonzero(b['query_owner']==i) for i in range(16)})
        g={k:profiles.mean_intervals(delta[ix],fam[ix]) for k,ix in cohorts.items() if len(ix)>=30};ci=np.asarray(g['all']['ci95_percentile'])
        contrasts.append(dict(name=name,after=bind(paths[after]),before=bind(paths[before]),primary=primary,groups=g,
            registered_utility=dict(useful_B15=bool(ci[0,0]>.005),B2000_guard=bool(ci[2,0]>=-.005),zero_B15_guard=bool(ci[6,1]<=.01)) if primary else {}))
    identities=[]
    for n in (16,64):
        names=('global_all',f'global_{n}',f'native_{n}')
        if all(k in data for k in names):
            a,b,c=[features(data[k]) for k in names]
            assert np.allclose((b-a)+(c-b),c-a,rtol=0,atol=1e-10)
            identities.append(dict(windows=n,per_query_feature_decomposition_exact_to_1e10=True))
    immutable(out/'contrasts.json',dict(status='complete',scientific_status='partial' if missing else 'complete',registration=bind(REG),dataset=ds,
        profiles={k:bind(p) for k,p in paths.items() if p.exists()},comparisons=contrasts,unavailable=missing,decomposition_checks=identities,
        feature_names=feature_names(next(iter(data.values()))),
        interpretation='Two primary system comparisons at the same1M population and source targets. Visibility restriction is a pure frozen-coordinate intervention. The remaining native-vs-restricted-global difference bundles training method, support, geometry and insertion; it is not an equal-capacity or equal-compute architecture effect.',
        movement='No between-map Euclidean displacement is reported across unrelated frames. Each frozen map retains its own original arrival invariance evidence.',
        scope='One-million clean references only; not a matched full-corpus result or a new universal map. Existing cost reports have different measurement scopes and are not converted to a causal speed ratio.',
        uncertainty='Conditional fixed-fit, exposed-family intervals. Two datasets, no seed/draw replication, confirmation or simultaneous inference.',promotion='Not assessed',completed_utc=now()))


if __name__=='__main__': globals()[sys.argv[1]](*sys.argv[2:])
