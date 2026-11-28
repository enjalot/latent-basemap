"""R19: independent query restarts within the same immutable owner."""
from .common import *
from .query_multistart_core import optimize
from .reference_queries import context
from .stage_benchmarks import job
from experiments.openalex_windows_20261024.query_geometry_core import full_scores
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_windows_20261024.scale_readout import array
from experiments.benchmark_20261019.review_development_reports import bootstrap
import multiprocessing as mp
import numpy as np
import time
import sys


METHODS=['querymultistart_ff2_s2','querymultistart_ff4_s2']
PRIMARY=METHODS[-1]
BASELINE='querylines8_s2'
QUAL=ROOT/'reports/query-multistart-qualification-v1.json'


def paths(n):
    n=int(n);assert n in [1000000,4000000]
    tag=f'{n//1000000}m';prefix='round19-query-multistart-'+tag
    return tag,prefix,ROOT/'registrations'/(prefix+'-v1.json'),ROOT/'reports'/(prefix+'-gate-v1.json')


def validate(rp):
    reg=read(rp);q=read(QUAL)
    assert reg['source']==bind(Path(__file__)) and reg['qualification']==bind(QUAL)
    assert q['status']=='passed'
    for key in ['core','line_core','score_core','inherited_qualification']:assert bind(q[key]['path'])==q[key]
    for binding in reg['numerical_dependencies']:assert bind(binding['path'])==binding
    return reg


def stage(count):
    n=int(count);tag,prefix,rp,output=paths(n);prior=None
    if n==4000000:
        prior=paths(1000000)[3];d=read(prior);assert d['status']=='complete'
        if not d['advance_to_4m']:
            immutable(rp,dict(status='closed_no_eligible_arm',prior_gate=bind(prior),source=bind(Path(__file__)),registered_utc=now()))
            immutable(output,dict(status='complete',advance_to_4m=False,reason='The registered 1M primary gate failed.',registration=bind(rp),completed_utc=now()))
            return
    name=f'reference{tag}-N2-fixed512-cold1000-fermi-u65536-s42';fp=ROOT/'fits'/name/'fit.json';fit=read(fp)
    panel=fit['panel'];baseline=ROOT/'scores'/name/BASELINE/panel/'summary.json'
    assert read(QUAL)['status']=='passed' and read(baseline)['status']=='complete'
    immutable(rp,dict(status='registered',round=19,parent_name=name,parent_fit=bind(fp),
        query_methods=METHODS,primary_method=PRIMARY,baseline=BASELINE,reference_count=n,panel=panel,
        source_support_rows=2000000,root_recipe='256 coarse owners subdivided to512, then fixed',
        qualification=bind(QUAL),prior_scale_gate=bind(prior) if prior else None,
        hypothesis='The original nearest-source-anchor trust ball can miss a different island containing more source neighbors inside the same tile. Several dispersed anchor starts may improve insertion while preserving tile ownership.',
        procedure='Select up to four of the same15 in-owner source anchors by deterministic farthest-first traversal in map coordinates, starting with source-nearest anchor0. Each anchor starts the unchanged two-sweep/eight-direction rank-region optimizer with the existing map15 scale as radius. Clip to the original half-open owner. Retain the frozen R4two-sweep result unless an exact owner-source15 score strictly improves. Two/four-start checkpoints share one run; four is primary.',
        query_independence='Each request uses only its own source anchors, frozen reference coordinates and owner geometry. No evaluation truth or other query participates. Single-request and reversed-request witnesses replay.',
        source_objective_scope='Owner-local source15 recovery; it is not global evaluation truth. Both initial location and searched trust region change together. No isolated seeding-effect or equal-runtime-control claim.',
        gates=dict(minimum_mean_B15_gain=.001,minimum_B15_paired_lower=0.,
            minimum_B2000_paired_lower=-.002,minimum_FFR01_paired_lower=-.002,
            minimum_FFR1_paired_lower=-.002,minimum_tile_B15_paired_lower=-.002),
        metrics='All six fixed/fractional budgets, zero-recovery and cohort tails, source-distance excess, tile coverage/loading and movement. Fixed reference density/shape/tissue are unchanged by construction and reuse parent reports. Broad geometry and source-region diagnostics use the new query coordinates.',
        transfer='Only the four-start primary passing the frozen 1M gate triggers 4M projection-reference evaluation, with the same test and every metric retained. No automatic8M extension. A passing4M result then receives a separately bound composition on both R7 adaptive4M maps and matched actual-support4M maps as available; it will not be reselected by individual composition outcomes.',
        related_literature=dict(source='https://www.cs.columbia.edu/~verma/classes/uml/ref/clustering_minimize_intercluster_distance_gonzalez.pdf',
            citation='Gonzalez (1985), Clustering to minimize the maximum intercluster distance',
            adaptation='Farthest-first representative selection supplies dispersed starting points from the15 source-positive map positions. The paper motivates covering geometry; its clustering approximation bound is not a guarantee for query recall or our optimizer.'),
        predecessor_evidence=[bind(ROOT/'reports/round15-query-halo-identical-placement-v1.json'),
            bind(ROOT/'reports/round11-query-cells-v2-gate.json')] if (ROOT/'reports/round11-query-cells-v2-gate.json').exists() else [bind(ROOT/'reports/round15-query-halo-identical-placement-v1.json')],
        cost='Report shared source-anchor lookup, preparation, additional four-start work and exact evaluation separately. Placement reuses source anchors; its timer is not end-to-end insertion latency.',
        numerical_dependencies=[bind(Path(__file__).with_name(file+'.py')) for file in ['reference_query_extension_score_v2','reference_comparison','tile_retrieval','source_excess']],
        resource_policy='One600-second/four-thread/6GiB CPU placement per scale; bounded exact GPU scoring. Original campaign caps and fit cutoff remain unchanged.',
        protected_roles_opened=False,source=bind(Path(__file__)),registered_utc=now()))
    placements=[ROOT/'placements'/name/m/'dev_queries.00000000-4096.json' for m in METHODS]
    job(prefix+'-place',[PYTHON,'-m',MODULE+'.query_multistart','place',str(n)],
        seconds=600,threads=4,memory=6,disk=.03,outputs=placements,dependencies=[rp,QUAL,baseline],priority=38)
    candidates={};dependencies=[]
    for method,placement in zip(METHODS,placements):
        score=ROOT/'scores'/name/method/panel/'summary.json';candidates[method]=str(score)
        job(prefix+'-'+method+'-score',[PYTHON,'-m',MODULE+'.reference_query_extension_score_v2',rp,name,method],
            gpu=True,seconds=300,threads=4,memory=16 if n==4000000 else 8,disk=.03,
            outputs=[score],dependencies=[placement],priority=23)
        excess=ROOT/'reports/source-excess'/name/(method+'.json')
        job(prefix+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',score,excess],
            seconds=300,threads=2,memory=8,disk=.01,outputs=[excess],dependencies=[score],priority=31)
        tile=ROOT/'tile-scores'/name/method/panel/'summary.json'
        job(prefix+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',score],
            seconds=600,threads=4,memory=12 if n==4000000 else 6,disk=.03,outputs=[tile],dependencies=[score],priority=32)
        dependencies.extend([score,excess,tile])
    cr=ROOT/'registrations'/(prefix+'-comparison-v1.json');comparison=ROOT/'reports'/cr.name
    immutable(cr,dict(control=str(baseline),candidates=candidates,output=str(comparison),parent_registration=bind(rp)))
    job(prefix+'-compare',[PYTHON,'-m',MODULE+'.reference_comparison',cr],seconds=300,threads=2,memory=6,disk=.02,
        outputs=[comparison],dependencies=[baseline,*candidates.values()],priority=30)
    base_tile=ROOT/'tile-scores'/name/BASELINE/panel/'summary.json'
    dependencies.extend([comparison,base_tile])
    job(prefix+'-readout',[PYTHON,'-m',MODULE+'.query_multistart','readout',str(n)],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[output],dependencies=dependencies,priority=33)
    if n==1000000:
        future=paths(4000000)
        job(future[1]+'-admission',[PYTHON,'-m',MODULE+'.query_multistart','stage','4000000'],
            seconds=180,threads=1,memory=2,disk=.01,outputs=[future[2]],dependencies=[output],priority=33)
    print('R19 dispersed-anchor query restarts registered',tag,flush=True)


def single_thread():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def task(args):
    rows,points,positives,initial,radii,lower,upper=args
    start=time.monotonic();coords=[];proxy=[];counts=[];seeds=[];winners=[]
    for i,row in enumerate(rows):
        result=optimize(points,positives[i],initial[i],radii[i],lower[i],upper[i])
        coords.append(result[0]);proxy.append(result[1]);counts.append(result[2]);winners.append(result[4])
        seed=np.full(4,-1,np.int32);seed[:len(result[3])]=result[3];seeds.append(seed)
    return rows,np.asarray(coords),np.asarray(proxy),np.asarray(counts),np.asarray(seeds),np.asarray(winners),time.monotonic()-start


def place(count):
    n=int(count);tag,prefix,rp,output=paths(n);reg=validate(rp);name=reg['parent_name'];start=time.monotonic()
    _,_,fp,fit,p,world,anchors=context(name);assert bind(fp)==reg['parent_fit'] and fit['reference_count']==n
    prep_path=ROOT/'data/reference-only-queries'/name/'complete.json';prep=read(prep_path);assert prep['fit']==bind(fp)
    a={k:array(prep['arrays'][k]) for k in ['scale','lower','upper']}
    bp=ROOT/'placements'/name/BASELINE/'dev_queries.00000000-4096.json';baseline=read(bp)
    assert baseline['fit']==bind(fp) and baseline['bitwise_independent_requests'];initial=array(baseline['coordinates'])
    owners=array(p['owner']);qo=owners[n:];owners=owners[:n];assert (owners[anchors]==qo[:,None]).all()
    order=np.argsort(owners,kind='stable');sizes=np.bincount(owners);begin=np.r_[0,np.cumsum(sizes)[:-1]]
    tasks=[];witnesses=[];before=np.empty(4096)
    for cell in np.unique(qo):
        refs=order[begin[cell]:begin[cell]+sizes[cell]];points=np.asarray(world[refs]);queries=np.flatnonzero(qo==cell)
        for first in range(0,len(queries),16):
            rows=queries[first:first+16];positive=np.asarray(world[anchors[rows]])
            args=(rows,points,positive,initial[rows],a['scale'][rows],a['lower'][rows],a['upper'][rows]);tasks.append(args)
            for index,row in enumerate(rows):
                before[row]=full_scores(points,initial[row:row+1],positive[index])[0]
                if row in [0,2048,4095]:witnesses.append((args,index))
    coords=np.empty((4096,2,2));proxy=np.empty((4096,2));counts=np.empty((4096,2),np.int64)
    seeds=np.empty((4096,4),np.int32);winners=np.empty((4096,2),np.int32);seen=np.zeros(4096,bool);worker_seconds=0.
    with mp.get_context('spawn').Pool(4,initializer=single_thread) as pool:
        for rows,c,pv,num,sd,win,seconds in pool.imap_unordered(task,tasks,chunksize=1):
            assert not seen[rows].any();seen[rows]=True
            coords[rows]=c;proxy[rows]=pv;counts[rows]=num;seeds[rows]=sd;winners[rows]=win;worker_seconds+=seconds
    assert seen.all() and (proxy[:,0]>=before).all() and (proxy[:,1]>=proxy[:,0]).all()
    for args,index in witnesses[::-1]:
        row=args[0][index];single=(np.array([row]),args[1],*[v[index:index+1] for v in args[2:]])
        result=task(single)
        for observed,expected in zip(result[1:6],[coords[row:row+1],proxy[row:row+1],counts[row:row+1],seeds[row:row+1],winners[row:row+1]]):
            np.testing.assert_array_equal(observed,expected)
    assert bind(fit['coordinates']['path'])==fit['coordinates'] and bind(fit['query_source15']['path'])==fit['query_source15']
    for i,method in enumerate(METHODS):
        value=coords[:,i];audit=Rectangles(p).audit(initial,value)
        assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
        folder=ROOT/'placements'/name/method;folder.mkdir(parents=True)
        path=folder/'dev_queries.00000000-4096.npy';assert not path.exists();np.save(path,value)
        auxiliary={}
        for key,values in [('proxy',np.c_[before,proxy[:,i]]),('selected_anchor_indices',seeds),('winning_start',winners[:,i]),('proposal_counts',counts[:,i])]:
            ap=folder/(key+'.npy');np.save(ap,values);auxiliary[key]=bind(ap)
        write(path.with_suffix('.json'),dict(status='complete',fit=bind(fp),coordinates=bind(path),method=method,
            registration=bind(rp),qualification=bind(QUAL),core=read(QUAL)['core'],source=bind(Path(__file__)),
            baseline_placement=bind(bp),preparation=bind(prep_path),query_interactions=False,all_evaluated_queries_fitted=False,
            shared_model_parameters_fitted=False,reference_coordinates_unchanged=True,
            density_shape_and_tissue_reference_arrays_unchanged=True,source_anchor_lookup_reused=True,
            selection_uses_global_evaluation_truth=False,bitwise_independent_requests=True,independent_request_witnesses=[0,2048,4095],
            full_owner_before_and_after_replay_all_queries=True,containment=audit,arrays=auxiliary,
            starts=2 if i==0 else 4,sweeps_per_start=2,directions_per_sweep=8,
            source_proxy_before=float(before.mean()),source_proxy_after=float(proxy[:,i].mean()),
            improved_queries=int((proxy[:,i]>before).sum()),
            changed_queries=int(np.any(value!=initial,axis=1).sum()),
            movement_over_map15_scale_quantiles=np.quantile(np.linalg.norm(value-initial,axis=1)/a['scale'],[0,.5,.95,1]).tolist(),
            worker_seconds=worker_seconds,elapsed_seconds=time.monotonic()-start,
            timing_note='One run computes both checkpoints including allfour starts; reused owner/source-anchor lookup and preparation are not included.',completed_utc=now()))
    print('R19 query restarts complete',tag,proxy.mean(0).tolist(),time.monotonic()-start,flush=True)


def readout(count):
    n=int(count);tag,prefix,rp,output=paths(n);reg=validate(rp);name=reg['parent_name'];panel=reg['panel']
    comparison=ROOT/'reports'/(prefix+'-comparison-v1.json');d=read(comparison)
    assert d['status']=='complete' and d['budget_labels']==['B15','B250','B2000','fraction_0.01pct','fraction_0.1pct','fraction_1pct']
    record=next(row for row in d['records'] if row['name']==PRIMARY)
    gp=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'];groups=array(gp)
    tiles=[]
    for method in [BASELINE,PRIMARY]:
        path=ROOT/'tile-scores'/name/method/panel/'summary.json';t=read(path);assert t['status']=='complete'
        tiles.append((path,{key:array(t['arrays'][key]) for key in ['recall','coverage','eligible_reference_count','budget_labels']}))
    base,candidate=tiles[0][1],tiles[1][1]
    for key in ['coverage','eligible_reference_count','budget_labels']:np.testing.assert_array_equal(base[key],candidate[key])
    delta=candidate['recall']-base['recall'];cis=[bootstrap(delta[:,j],groups).tolist() for j in range(6)]
    g=reg['gates'];checks=dict(B15_mean=record['differences'][0]>=g['minimum_mean_B15_gain'],
        B15_lower=record['ci95'][0][0]>g['minimum_B15_paired_lower'],
        B2000_lower=record['ci95'][2][0]>=g['minimum_B2000_paired_lower'],
        FFR01_lower=record['ci95'][4][0]>=g['minimum_FFR01_paired_lower'],
        FFR1_lower=record['ci95'][5][0]>=g['minimum_FFR1_paired_lower'],
        tile_B15_lower=cis[0][0]>=g['minimum_tile_B15_paired_lower'])
    passed=all(checks.values())
    immutable(output,dict(status='complete',registration=bind(rp),comparison=bind(comparison),primary_global=record,
        gate_components=checks,advance_to_4m=passed if n==1000000 else False,
        **({'four_million_replication_gate':passed} if n==4000000 else {}),
        tile_reports=[bind(path) for path,_ in tiles],tile_differences=delta.mean(0).tolist(),tile_ci95=cis,
        loading_and_coverage_identical=True,reference_density_metrics_unchanged=True,
        uncertainty='2000 paired identity-family draws; public development queries and fixed references. Pointwise intervals do not adjust for method selection or seed variation.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('R19 gate',tag,passed,record['differences'][0],flush=True)


if __name__=='__main__':{'stage':stage,'place':place,'readout':readout}[sys.argv[1]](*sys.argv[2:])
