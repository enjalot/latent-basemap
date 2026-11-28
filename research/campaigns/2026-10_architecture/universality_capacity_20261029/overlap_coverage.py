"""Frozen overview-window coverage ceilings; no new layout or retrieval claim."""
from .common import *
from . import hierarchy_overview_charts as parent, frame_translation_math as geometry, capacity_dimension
from .jobs import spec,enqueue
from .hierarchy_score_ids_v3 import canonical_subtruth
from experiments.universality_capacity_20261028 import profiles,observed_training
from experiments.benchmark_20261019 import truth
import numpy as np
import io,sys,time

REG=ROOT/'registrations/hierarchy-overlap-coverage-v1.json'
QUAL=ROOT/'reports/hierarchy-overlap-coverage-qualification-v1.json'
ENROLLED=ROOT/'audits/overlap-coverage-enrollment-v1.json'
EXPERIMENT='UC-B2-H11-overlap-coverage-v1'
POPULATIONS=('65536','262144','262144-fixed65536')
POLICIES=('owner','nearest_adjacent','adjacent_union','two_hop_union','all_windows',
          'oracle_adjacent_one','oracle_any_one')
FEATURES=('coverage','zero_coverage',*[f'unreachable_{v:g}' for v in profiles.TARGETS],
          'candidate_rows','candidate_fraction','windows')
PAIRS=(('nearest_adjacent','owner'),('adjacent_union','owner'),('two_hop_union','adjacent_union'),
       ('oracle_adjacent_one','nearest_adjacent'),('oracle_any_one','oracle_adjacent_one'),('all_windows','two_hop_union'))


def directory(ds):return ROOT/'hierarchy'/ds/'overlap-coverage-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def hop_distances(edges):
    distance=np.full((16,16),32,np.int64);np.fill_diagonal(distance,0)
    distance[edges[:,0],edges[:,1]]=1;distance[edges[:,1],edges[:,0]]=1
    for k in range(16):distance=np.minimum(distance,distance[:,k,None]+distance[None,k,:])
    assert np.array_equal(distance,distance.T) and distance.max()<16
    return distance


def selections(z,owner,mass,edges,segments,hops):
    owner=np.asarray(owner,np.int64);n=len(owner);rows=np.arange(n)
    own=np.zeros((n,16),bool);own[rows,owner]=True
    nearest,_,_=geometry.nearest_adjacent(z,owner,edges,segments)
    near=own.copy();near[rows,nearest]=True
    one=hops[owner]<=1;two=hops[owner]<=2;full=np.ones_like(own)
    oracle=[]
    for allowed in (hops[owner]==1,~own):
        # Known source targets supply a diagnostic upper bound only. Lowest
        # chart ID resolves equal source-mass ties; no payload-based tie tuning.
        chosen=np.argmax(np.where(allowed,mass,-np.inf),axis=1)
        assert allowed[rows,chosen].all()
        mask=own.copy();mask[rows,chosen]=True;oracle.append(mask)
    masks=np.stack([own,near,one,two,full,*oracle],axis=1)
    assert np.all(~own|near) and np.all(~near|one) and np.all(~one|two) and np.all(~two|full)
    assert np.all(masks[:,1].sum(1)==2) and np.all(masks[:,5:].sum(2)==2)
    return masks


def values(masks,mass,counts):
    coverage=np.sum(masks*mass[:,None,:],axis=2)
    payload=np.sum(masks*counts[None,None,:],axis=2,dtype=np.int64)
    windows=masks.sum(2)
    assert np.all((coverage>=-1e-12)&(coverage<=1+1e-12))
    assert np.allclose(coverage[:,4],1,atol=1e-12,rtol=0) and np.all(payload[:,4]==counts.sum())
    assert np.all(coverage[:,1]<=coverage[:,5]+1e-12) and np.all(coverage[:,5]<=coverage[:,6]+1e-12)
    features=np.concatenate([coverage[:,:,None],(coverage==0)[:,:,None],
        (coverage[:,:,None]+1e-12<profiles.TARGETS),payload[:,:,None],
        payload[:,:,None]/counts.sum(),windows[:,:,None]],axis=2).astype(np.float64)
    assert features.shape==(len(mass),len(POLICIES),len(FEATURES))
    return features,coverage,payload


def qualify():
    registry();lower=np.zeros((32,2));upper=np.zeros((32,2))
    points=np.array([(i%4,i//4) for i in range(16)],np.float64)
    lower[16:]=points;upper[16:]=points+1
    edges,segments=geometry.adjacency(dict(lower=lower,upper=upper))
    expected={(i,j) for i in range(16) for j in range(i+1,16) if np.abs(points[i]-points[j]).sum()==1}
    assert set(map(tuple,edges))==expected and len(edges)==24
    hops=hop_distances(edges);assert np.array_equal(hops,np.abs(points[:,None]-points).sum(2))
    rng=np.random.default_rng(301011);owner=np.r_[np.arange(16),np.arange(16)]
    z=points[owner]+rng.uniform(.1,.9,size=(32,2));mass=rng.uniform(size=(32,16));mass/=mass.sum(1,keepdims=True)
    mass[0]=1/16 # tied source masses exercise the frozen chart-ID rule
    masks=selections(z,owner,mass,edges,segments,hops);counts=np.arange(16)+16
    features,cov,payload=values(masks,mass,counts)
    # Independent point-level membership oracle, including fractional weights.
    ro=np.repeat(np.arange(16),counts)
    for q in range(len(z)):
        point_weights=15*mass[q,ro]/counts[ro]
        assert np.all((point_weights>0)&(point_weights<=1)) and abs(point_weights.sum()-15)<1e-12
        for m in range(len(POLICIES)):
            allowed=[j for j in range(16) if masks[q,m,j]]
            selected=np.array([v in allowed for v in ro])
            assert abs(cov[q,m]-point_weights[selected].sum()/15)<1e-12
            assert payload[q,m]==selected.sum()
        adjacent=np.flatnonzero(hops[owner[q]]==1)
        choices=[j for j in range(16) if j!=owner[q]]
        for m,allowed in ((5,adjacent),(6,choices)):
            chosen=min(allowed,key=lambda j:(-mass[q,j],j))
            assert set(np.flatnonzero(masks[q,m]))=={int(owner[q]),int(chosen)}
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[16:32,0:16,0]):
        assert np.array_equal(masks[ix],selections(z[ix],owner[ix],mass[ix],edges,segments,hops))
    stream=io.BytesIO();np.savez_compressed(stream,masks=masks,features=features,hops=hops);stream.seek(0)
    recovered=np.load(stream)
    for key,val in [('masks',masks),('features',features),('hops',hops)]:assert np.array_equal(recovered[key],val)
    immutable(QUAL,dict(status='passed',registration=bind(REG),grid_positive_length_adjacency_exact=True,
        grid_hop_distance_exact=True,source_mass_and_candidate_payload_match_independent_point_membership=True,
        oracle_choices_match_exhaustive_two_window_candidates=True,oracle_ties_lowest_chart_id=True,
        nested_geometric_policies=True,reverse_singleton_mixed_duplicate_reload_exact=True,
        scope='Synthetic numerical qualification only; no corpus coverage outcome or scientific replication.',completed_utc=now()))


def run(ds,population):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed' and population in POPULATIONS
    inp=r['inputs'][ds];projection=read(checked(inp['projection']));a=np.load(checked(projection['arrays']))
    tree=np.load(checked(read(checked(inp['prepare']))['router']));edges,segments=geometry.adjacency(tree);hops=hop_distances(edges)
    owner=a['query_owner'][:4096];z=a['queries_global'][:4096]
    assert np.array_equal(parent.spatial.route(z,tree,4)-16,owner)
    n=65536 if population=='65536' else 262144
    ids=np.asarray(a['query_ids'],np.int64);ref=np.asarray(a['reference_ids'][:n],np.int64);ro=a['reference_owner'][:n]
    assert not np.isin(ids[:4096],ref).any()
    trp=checked(inp['truth'][population]);tr=observed_training.load_truth(trp.parent)
    assert truth.array_sha256(ids)==tr['query_ids_sha256']
    assert truth.array_sha256(ref)==tr['reference_ids_sha256']
    assert truth.array_sha256(np.sort(ref))==tr['reference_ids_set_sha256']
    tr=canonical_subtruth(tr,np.arange(4096),ids[:4096])
    order=np.argsort(ref,kind='stable');where=np.searchsorted(ref[order],tr['ids'])
    assert (where<len(ref)).all();where=order[where];assert np.array_equal(ref[where],tr['ids'])
    query=np.repeat(np.arange(4096),np.diff(tr['offsets']));mass=np.zeros((4096,16),np.float64)
    np.add.at(mass,(query,ro[where]),tr['weights']);mass/=15
    assert np.allclose(mass.sum(1),1,atol=1e-12,rtol=0)
    masks=selections(z,owner,mass,edges,segments,hops);counts=np.bincount(ro,minlength=16)
    features,cov,payload=values(masks,mass,counts)
    baseline=read(checked(inp['baseline'][population]));old=np.load(checked(baseline['per_query']))
    assert np.array_equal(ids[:4096],old['query_ids']) and np.array_equal(a['query_families'][:4096],old['query_families'])
    discrepancy=float(np.max(np.abs(cov[:,0]-old['coverage'])))
    assert discrepancy<1e-12 and np.array_equal(payload[:,0],old['eligible_reference_count'])
    for ix in (np.arange(31,-1,-1),np.array([0]),np.r_[32:64,0:32,0]):
        assert np.array_equal(masks[ix],selections(z[ix],owner[ix],mass[ix],edges,segments,hops))
    boundary=a['overview_query_boundary_margin'][:4096]<.1
    cohorts={'all':np.arange(4096),'boundary':np.flatnonzero(boundary),'interior':np.flatnonzero(~boundary)}
    cohorts.update({f'window_{i}':np.flatnonzero(owner==i) for i in range(16)})
    families=a['query_families'][:4096];summaries={};paired=[]
    for j,policy in enumerate(POLICIES):
        groups={}
        for group,ix in cohorts.items():
            if len(ix)<30:continue
            groups[group]=dict(queries=len(ix),mean_intervals=profiles.mean_intervals(features[ix,j],families[ix]),
                quantile_levels=[0,.05,.1,.5,.9,.95,.99,1],
                coverage_quantiles=np.quantile(cov[ix,j],[0,.05,.1,.5,.9,.95,.99,1]).tolist(),
                payload_quantiles=np.quantile(payload[ix,j],[0,.05,.1,.5,.9,.95,.99,1]).tolist())
        summaries[policy]=groups
    for candidate,base in PAIRS:
        delta=features[:,POLICIES.index(candidate)]-features[:,POLICIES.index(base)]
        paired.append(dict(candidate=candidate,baseline=base,groups={key:profiles.mean_intervals(delta[ix],families[ix]) for key,ix in cohorts.items() if len(ix)>=30}))
    by_hop=np.zeros((4096,int(hops.max())+1),np.float64)
    for k in range(by_hop.shape[1]):by_hop[:,k]=np.sum(mass*(hops[owner]==k),axis=1)
    assert np.allclose(by_hop.sum(1),1,atol=1e-12,rtol=0)
    for model,limit in ((0,0),(2,1),(3,2)):
        assert np.allclose(cov[:,model],by_hop[:,:limit+1].sum(1),atol=1e-12,rtol=0)
    out=directory(ds);out.mkdir(parents=True,exist_ok=True);path=out/(population+'.npz')
    np.savez_compressed(path,query_ids=ids[:4096],query_families=families,owner=owner,boundary=boundary,
        source_mass_by_window=mass,source_mass_by_hop=by_hop,selections=masks,features=features,
        coverage=cov,candidate_rows=payload,reference_owner_counts=counts,edges=edges,segments=segments,hops=hops)
    immutable(out/(population+'.json'),dict(status='complete',registration=bind(REG),dataset=ds,population=population,
        reference_rows=n,queries=4096,projection=inp['projection'],truth=inp['truth'][population],baseline_profile=inp['baseline'][population],per_query=bind(path),
        policy_order=POLICIES,feature_order=FEATURES,summaries=summaries,paired=paired,
        source_mass_by_hop=profiles.mean_intervals(by_hop,families),adjacent_pairs=len(edges),graph_diameter=int(hops.max()),
        baseline_coverage_max_abs_arithmetic_difference=discrepancy,baseline_candidate_counts_exact=True,
        independent_selection_identity_checks=True,
        validity='Source truth, identities and weights retained. Owner coverage and candidate counts reproduce the existing H5 profile. Geometric membership is a fixed function of the retained overview; later arrivals do not move earlier coordinates.',
        mechanism='Geometric nearest-adjacent versus ideal best adjacent isolates a two-window selection gap; ideal adjacent versus unrestricted ideal extra window isolates a nonadjacency gap at that cardinality. One/two-hop unions retain their full candidate-payload tradeoff.',
        utility='Coverage ceilings and candidate-row proxies only. No achieved neighbor-ranking, multi-chart coordinates, latency, seam continuity or end-to-end serving result is claimed. Truth-using oracle rules are not deployable selectors.',
        uncertainty='Conditional2000 family intervals on4096 existing exposed queries and fixed windows; quantiles descriptive. No fit/draw or simultaneous inference.',
        promotion='Not assessed; coverage does not inherit a B15 quality pass.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def density(ds):
    start=time.monotonic();registry();out=directory(ds);paths=[out/(p+'.json') for p in POPULATIONS]
    records=[read(p) for p in paths];a,b,c=[np.load(checked(r['per_query'])) for r in records]
    for other in (b,c):
        for key in ('query_ids','query_families','owner','hops','boundary'):assert np.array_equal(a[key],other[key])
    assert np.array_equal(a['selections'][:,:5],b['selections'][:,:5])
    assert np.array_equal(a['selections'],c['selections'])
    assert np.allclose(a['source_mass_by_window'],c['source_mass_by_window'],atol=1e-12,rtol=0)
    assert np.allclose(a['coverage'],c['coverage'],atol=1e-12,rtol=0)
    assert np.all(c['candidate_rows']>=a['candidate_rows'])
    families=a['query_families'];comparisons=[]
    for name,before,after in (('fixed_targets_added_candidates',a,c),('changed_source_targets',c,b)):
        for j,policy in enumerate(POLICIES):
            delta=after['features'][:,j]-before['features'][:,j]
            comparisons.append(dict(name=name,policy=policy,paired=profiles.mean_intervals(delta,families)))
    immutable(out/'density.json',dict(status='complete',registration=bind(REG),dataset=ds,profiles=[bind(p) for p in paths],
        feature_order=FEATURES,comparisons=comparisons,fixed_targets_preserve_all_selections_and_coverage=True,
        fixed_targets_candidate_payload_monotone=True,
        scope='Same memberships and fixed65536targets preserve coverage while reference payload grows to262144. Changed-current-target effects are separate. Oracle selections may change with current targets; geometric rules remain input-only. No ranking is performed.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    import shutil
    old=parent.registry();inputs={}
    for ds in ('openalex','monet'):
        p=parent.directory(ds)
        inputs[ds]=dict(prepare=bind(p/'prepare.json'),projection=bind(p/'projection.json'),truth={},baseline={})
        for pop in POPULATIONS:
            label='truth-fixed65536-at-262144' if pop.endswith('fixed65536') else 'truth-clean-'+pop
            inputs[ds]['truth'][pop]=bind(p/label/'truth.json')
            inputs[ds]['baseline'][pop]=bind(p/(pop+'-local_window.json'))
            assert read(checked(inputs[ds]['baseline'][pop]))['status']=='complete'
    sources=list(dict.fromkeys([str(__file__),str(parent.__file__),str(geometry.__file__),str(capacity_dimension.__file__),
        str(profiles.__file__),str(observed_training.__file__),str(truth.__file__),canonical_subtruth.__code__.co_filename,
        *[b['path'] for b in old['sources']]]))
    jobs=[]
    def need(p,status='complete'):return dict(path=str(p),status=status)
    def draft(action,ds='shared',pop=None,seconds=120,threads=2,outputs=(),deps=()):
        jobs.append(dict(id='36-overlap-coverage-'+action+'-'+ds+('-'+pop if pop else ''),action=action,dataset=ds,population=pop,
            seconds=seconds,threads=threads,gpu=False,outputs=list(map(str,outputs)),dependencies=list(deps)))
    archives=[need(ROOT/'archives'/f'{ds}-A4000000-w2048-d3-s42.json') for ds in inputs]
    draft('qualify',seconds=90,threads=1,outputs=[QUAL],deps=archives)
    for ds in inputs:
        out=directory(ds)
        for pop in POPULATIONS:draft('run',ds,pop,outputs=[out/(pop+'.json')],deps=[need(QUAL,'passed')])
        draft('density',ds,seconds=180,outputs=[out/'density.json'],deps=[need(out/(p+'.json')) for p in POPULATIONS])
    with admission_lock(ROOT):
        bounds=capacity_dimension.forecast(jobs)
        full=read(ROOT/'registrations/capacity-full-corpus-v1.json')['forecasts']
        postpeak=full['post_capacity_peak_gib']+.02;peak=max(postpeak,full['combined_peak_gib']);assert peak<6
        assert shutil.disk_usage('/data').free/GIB-max(0,peak-campaign_disk_used(ROOT)/GIB)>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        assert datetime.now(timezone.utc).timestamp()+4*3600<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(parent.REG),
            sources=[bind(p) for p in sources],inputs=inputs,phase='larger_followup',
            question='How much source-neighbor exclusion in the reusable overview atlas is recoverable by fixed adjacent-window unions, and at what candidate payload?',
            motivation='H9 source-window placement improves rankings while fixed coverage still forbids half-source recovery for many queries. H5 overview windows improve coverage but leave exclusions. The original H0 halo diagnostic used a different neural overview and hierarchy; it does not identify the available neighbors in these16reusable native-chart windows.',
            design='No new fit, point projection, neighbor-rank search, source relationship, embedding or dataset. Reuse H5 frozen16leaf overview tree, held-out point owners, source15 truths and262144nested reference prefix. Only hypothetical candidate-window membership changes; existing point coordinates remain unchanged.',
            policies=list(POLICIES),policy_definitions=dict(owner='Existing single owner leaf.',nearest_adjacent='Owner plus leaf across the nearest positive-length shared boundary segment, using only fixed query overview coordinates; edge-order tie rule inherited.',
                adjacent_union='Owner plus every leaf sharing a positive-length boundary. Corner-only contact excluded.',two_hop_union='Owner plus leaves at most two graph hops away.',all_windows='All16leaves: identity/coverage ceiling control.',
                oracle_adjacent_one='Owner plus adjacent leaf with most known source15 mass, lowest chart-ID ties. Unavailable ideal selector; diagnostic only.',
                oracle_any_one='Owner plus any other leaf with most known source15 mass, lowest chart-ID ties. Unavailable ideal selector; diagnostic only.'),
            identifiability='Same-two-window-cardinality nearest versus oracle-adjacent isolates selection quality, while oracle-any versus oracle-adjacent exposes nonlocality in this overview. Candidate row counts need not match even at matched window cardinality and are retained. Multiwindow coverage says nothing about how to combine incompatible chart coordinates or ranks.',
            data_roles='Existing4096exposed dev query families,65536/262144clean references, and original65536targets under262144competition. Training-defined overview and boundary margins unchanged. No calibration tuning, confirmation or predecessor reserve access.',
            evaluation='Per-query coverage/source mass by window and graph-hop distance, all selected windows, candidate row count/fraction, zero coverage and unreachable10/25/50/75/90% targets, full quantiles. Paired conditional2000family intervals overall, boundary/interior and16window cohorts with>=30queries. Fixed targets must preserve membership and coverage while payload grows.',
            comparisons=[dict(candidate=a,baseline=b) for a,b in PAIRS],
            validity_gates='Independent4x4grid adjacency/hops, exhaustive oracle-choice and point-membership checks including fractional mass/ties, nesting/order/singleton/mixed/duplicate/reload. Original source/query/reference hashes, alltruth IDs present, total mass1, owner baseline coverage within1e-12 and exact candidate counts. No outcome-based omission.',
            scientific_gates='No new utility threshold. Original B15/harm gates remain unchanged for actual ranking experiments; coverage ceilings cannot pass them. Oracle selectors are not deployment candidates.',
            stopping='One closed-form profile per dataset/population and one density comparison per dataset.90s qualification,120s/profile,180s/density; no automatic retry or expanded roster. Any validity/resource failure stays unresolved. No new fit, candidate-ranking or serving implementation follows automatically.',
            promotion='Not assessed.',forecasts=dict(**bounds,new_retained_gib_bound=.02,post_capacity_peak_gib=postpeak,combined_peak_gib=peak,
                storage_dependency='Qualification follows both wider3D archives. No overlap with large fit scratch. Existing CPU/GPU aggregate guards andhour35cutoff remain.',
                work_formula='Closed-form mass aggregation and7policy×16window memberships, not pairwise vector distances or map-neighbor ranking. Reuse existing source truth and projection. Hard stage bounds include all loading/validation/uncertainty.'),stages=jobs))
        for d in jobs:
            args=[d['action']]+([] if d['dataset']=='shared' else [d['dataset']])+([d['population']] if d['population'] else [])
            j=spec(d['id'],MODULE+'.overlap_coverage',args,threads=d['threads'],memory=4,seconds=d['seconds'],disk=.003,
                outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=sources,
                category='preparation' if d['action']=='qualify' else 'experiment')
            j['research_phase']='larger_followup';enqueue(j,[need(ENROLLED),*d['dependencies']])
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[d['id'] for d in jobs],forecasts=bounds,created_utc=now()))
    print(json.dumps(read(REG)['forecasts'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
