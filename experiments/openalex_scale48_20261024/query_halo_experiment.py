"""R15: immutable-owner query placement with bounded cross-owner competitors."""
from .common import *
from .query_halo_core import envelope
from .query_lines_core import improve
from .reference_queries import context
from .stage_benchmarks import job
from experiments.openalex_windows_20261024.query_geometry_core import full_scores,distance
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_windows_20261024.scale_readout import array
from experiments.benchmark_20261019.review_development_reports import bootstrap
from scipy.spatial import cKDTree
import multiprocessing as mp
import numpy as np
import time
import sys


CONTROL='querylines8_extra2'
CANDIDATE='queryhalo8_extra2'
BASELINE='querylines8_s2'
METHODS=[CONTROL,CANDIDATE]
QUAL=ROOT/'reports/query-halo-qualification-v1.json'


def paths(n):
    tag=str(n//1000000)+'m';prefix='round15-query-halo-'+tag
    return tag,prefix,ROOT/'registrations'/(prefix+'-v1.json'),ROOT/'reports'/(prefix+'-gate-v1.json')


def setup(n):
    tag,prefix,rp,output=paths(n);reg=read(rp);name=reg['parent_name']
    _,_,fp,fit,p,world,anchors=context(name)
    assert bind(fp)==reg['parent_fit'] and fit['reference_count']==n
    q=read(QUAL);assert q['status']=='passed' and bind(QUAL)==reg['qualification']
    assert q['core']==bind(Path(__file__).with_name('query_halo_core.py'))
    assert q['reused_line_core']==bind(Path(__file__).with_name('query_lines_core.py'))
    assert reg['source']==bind(Path(__file__))
    prep=ROOT/'data/reference-only-queries'/name/'complete.json';a=read(prep)
    assert a['fit']==bind(fp)
    arrays={k:array(a['arrays'][k]) for k in ['scale','lower','upper']}
    placements={}
    for method in [BASELINE,'micro_source10']:
        b=ROOT/'placements'/name/method/'dev_queries.00000000-4096.json';d=read(b)
        assert d['fit']==bind(fp) and d['bitwise_independent_requests']
        placements[method]=(array(d['coordinates']),bind(b))
    return reg,name,fp,fit,p,world,anchors,arrays,placements


def stage(count):
    n=int(count);assert n in [1000000,4000000]
    tag,prefix,rp,output=paths(n)
    admission=None
    if n==4000000:
        prior=paths(1000000)[3];d=read(prior);assert d['status']=='complete'
        admission=bind(prior)
        if not d['advance_to_4m']:
            immutable(rp,dict(status='closed_no_eligible_arm',prior_gate=admission,source=bind(Path(__file__)),registered_utc=now()))
            immutable(output,dict(status='complete',advance_to_4m=False,reason='The1M primaryhalo gate didnotpass.',registration=bind(rp),completed_utc=now()))
            return
    name=f'reference{tag}-N2-fixed512-cold1000-fermi-u65536-s42';fp=ROOT/'fits'/name/'fit.json'
    panel=read(fp)['panel'];baseline=ROOT/'scores'/name/BASELINE/panel/'summary.json'
    assert read(QUAL)['status']=='passed'
    immutable(rp,dict(status='registered',round=15,parent_name=name,parent_fit=bind(fp),
        query_methods=METHODS,primary_method=CANDIDATE,matched_control=CONTROL,baseline=BASELINE,
        reference_count=n,panel=panel,qualification=bind(QUAL),prior_scale_gate=admission,
        hypothesis='Cross-owner map competitors can invalidate owner-only query objectives even when query coordinates stay inside their immutable tile. A bounded ghost neighborhood can expose those competitors without fitting any references.',
        procedure='Both arms start from frozen R4two-sweep coordinates and run two additional8-direction sweeps with identical trust balls andbounds. Control scores original owner references. Halo scores a certified subset containing every possible full-map top15 inside that trustball,plus the same15 owner-local source positives. No global evaluation truth is read by placement. Unaffectedqueries reuse control coordinates exactly.',
        envelope='WithD the full-map15th radius at trustcenterc andr the allowed movement,all possible map top15 lie withinD+2r ofc. Preserve complete cutoff ties and addsource-positiveIDs. This certifies top15membership,not full ranks outside top15.',
        pilot_gate=dict(minimum_potential_mean_gain=.001,max_candidates_per_query=16384,max_total_candidates=2000000,
                        action='Close without optimization if fewer than5/4096queries have any cross-owner candidate,or geometric resource caps fail. No truncation.'),
        quality_gate='Halo versus equal-extra-sweep ownercontrol: mean globalB15 gain>=.001 andpairedlower>0; B2000 pairedlower>=-.005; tile-restrictedB15 pairedlower>=-.002. Retain all6budgets,sourceexcess,loading,coverage andcohorts. Compare both arms with baseline separately.',
        scaling='1Mheldout selection to4Mprojection transfer; fixed2Msource support and512owners. Distinct populations,not a nested scaling law. Noautomatic8Mtransfer.',
        related_literature=dict(source='https://docs.lammps.org/stable/Developer_par_neigh.html',
            accessed_utc=now(),adaptation='Verlet-style displacement buffers and neighboring ghost references motivate a frozen topk candidate envelope. This is not a molecular simulation,force cutoff,periodic boundary condition or particle migration.'),
        prior_work='The earlier campaign round28 used a parent-halo training loss and failed its matched extra-dose gate. This round changes only independent query placement on fixed references,with a geometric completeness bound and equal additional direction counts.',
        cost='Report envelope construction,full-coordinate index,candidate counts,owner/halo optimization andglobal evaluation separately. Ghost coordinates can require neighboring-tile reads;final point owners andtile retrieval populations stayfixed.',
        protected_roles_opened=False,source=bind(Path(__file__)),registered_utc=now()))
    canary=ROOT/'data/query-halo'/name/'complete.json'
    job(prefix+'-envelope',[PYTHON,'-m',MODULE+'.query_halo_experiment','canary',str(n)],
        seconds=300,threads=4,memory=8,disk=.1,outputs=[canary],dependencies=[rp,QUAL,baseline],priority=38)
    evaluation=ROOT/'registrations'/(prefix+'-evaluation-v1.json')
    job(prefix+'-admit',[PYTHON,'-m',MODULE+'.query_halo_experiment','admit',str(n)],
        seconds=180,threads=1,memory=2,disk=.01,outputs=[evaluation],dependencies=[canary],priority=33)
    if n==1000000:
        future=paths(4000000)
        job(future[1]+'-admission',[PYTHON,'-m',MODULE+'.query_halo_experiment','stage','4000000'],
            seconds=180,threads=1,memory=2,disk=.01,outputs=[future[2]],dependencies=[output],priority=33)
    print('R15 registered',tag,flush=True)


def canary(count):
    n=int(count);start=time.monotonic();reg,name,fp,fit,p,world,anchors,a,placements=setup(n)
    center=placements['micro_source10'][0];owners=array(p['owner']);qowner=owners[n:];owners=owners[:n]
    assert (owners[anchors]==qowner[:,None]).all()
    tree=cKDTree(world);offsets=[0];indices=[];records=[]
    for row in range(4096):
        ix,meta=envelope(world,tree,center[row],a['scale'][row],anchors[row])
        ghosts=int(np.count_nonzero(owners[ix]!=qowner[row]))
        records.append(dict(query=row,ghost_count=ghosts,**meta));indices.append(ix);offsets.append(offsets[-1]+len(ix))
    witnesses=[]
    for row in [0,2048,4095]:
        angle=np.arange(8)*np.pi/4
        positions=np.vstack([center[row],center[row]+a['scale'][row]*np.c_[np.cos(angle),np.sin(angle)]])
        ix=indices[row];d=distance(world,positions);cutoff=np.partition(d,14,axis=1)[:,14]
        inside=np.zeros(n,bool);inside[ix]=True
        assert not ((d<=cutoff[:,None])&~inside[None,:]).any()
        np.testing.assert_array_equal(full_scores(world,positions,world[anchors[row]]),
                                      full_scores(world[ix],positions,world[anchors[row]]))
        witnesses.append(dict(query=row,positions=len(positions),all_full_map_top15_members_present=True))
    candidate_counts=np.array([r['candidate_count'] for r in records]);ghosts=np.array([r['ghost_count'] for r in records])
    limit=reg['pilot_gate'];affected=int((ghosts>0).sum());potential=affected/4096
    eligible=bool(potential>=limit['minimum_potential_mean_gain'] and candidate_counts.max()<=limit['max_candidates_per_query'] and candidate_counts.sum()<=limit['max_total_candidates'])
    out=ROOT/'data/query-halo'/name;out.mkdir(parents=True)
    arrays={}
    for key,value in [('offsets',np.asarray(offsets,np.int64)),('indices',np.concatenate(indices)),('ghost_counts',ghosts)]:
        path=out/(key+'.npy');np.save(path,value);arrays[key]=bind(path)
    immutable(out/'complete.json',dict(status='complete',registration=bind(paths(n)[2]),fit=bind(fp),
        arrays=arrays,records=records,affected_queries=affected,maximum_possible_mean_gain=potential,
        candidate_quantiles=np.quantile(candidate_counts,[0,.5,.9,.99,1]).tolist(),total_candidates=int(candidate_counts.sum()),
        full_reference_membership_witnesses=witnesses,eligible_for_optimization=eligible,
        bound_scope='Unchanged queries copy the matched control exactly; recall is bounded0to1. The affectedquery fraction therefore upperbounds possible mean gain over that control,not a measured gain.',
        reference_coordinates_unchanged=fit['coordinates'],source=bind(Path(__file__)),elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('R15 envelope',affected,candidate_counts.max(),candidate_counts.sum(),eligible,flush=True)


def admit(count):
    n=int(count);tag,prefix,rp,output=paths(n);reg=read(rp);name=reg['parent_name'];panel=reg['panel']
    cp=ROOT/'data/query-halo'/name/'complete.json';c=read(cp);ep=ROOT/'registrations'/(prefix+'-evaluation-v1.json')
    assert c['registration']==bind(rp)
    immutable(ep,dict(status='admitted' if c['eligible_for_optimization'] else 'closed_at_geometric_gate',
        registration=bind(rp),envelope=bind(cp),source=bind(Path(__file__)),registered_utc=now()))
    if not c['eligible_for_optimization']:
        immutable(output,dict(status='complete',advance_to_4m=False,registration=bind(rp),evaluation=bind(ep),
            reason='Geometric gain bound or resourcecap failed; noquery optimization orscore.',completed_utc=now()));return
    placements=[ROOT/'placements'/name/m/'dev_queries.00000000-4096.json' for m in METHODS]
    job(prefix+'-place',[PYTHON,'-m',MODULE+'.query_halo_experiment','place',str(n)],
        seconds=600,threads=4,memory=8,disk=.03,outputs=placements,dependencies=[ep,cp],priority=38)
    scores={};dependencies=[]
    for method,placement in zip(METHODS,placements):
        score=ROOT/'scores'/name/method/panel/'summary.json';scores[method]=str(score)
        job(prefix+'-'+method+'-score',[PYTHON,'-m',MODULE+'.reference_query_extension_score_v2',rp,name,method],
            gpu=True,seconds=300,threads=4,memory=16 if n==4000000 else 8,disk=.03,outputs=[score],dependencies=[placement],priority=23)
        ex=ROOT/'reports/source-excess'/name/(method+'.json')
        job(prefix+'-'+method+'-excess',[PYTHON,'-m',MODULE+'.source_excess',score,ex],
            seconds=300,threads=2,memory=8,disk=.01,outputs=[ex],dependencies=[score],priority=31)
        tile=ROOT/'tile-scores'/name/method/panel/'summary.json'
        job(prefix+'-'+method+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',score],
            seconds=600,threads=4,memory=12 if n==4000000 else 6,disk=.03,outputs=[tile],dependencies=[score],priority=32)
        dependencies.extend([score,ex,tile])
    for label,control,candidates in [('baseline',str(ROOT/'scores'/name/BASELINE/panel/'summary.json'),scores),
                                     ('matched',scores[CONTROL],{CANDIDATE:scores[CANDIDATE]})]:
        cr=ROOT/'registrations'/(prefix+'-vs-'+label+'-v1.json');comparison=ROOT/'reports'/cr.name
        immutable(cr,dict(control=control,candidates=candidates,output=str(comparison),parent_registration=bind(rp)))
        job(prefix+'-vs-'+label,[PYTHON,'-m',MODULE+'.reference_comparison',cr],
            seconds=300,threads=2,memory=6,disk=.02,outputs=[comparison],dependencies=[control,*candidates.values()],priority=30)
        dependencies.append(comparison)
    job(prefix+'-readout',[PYTHON,'-m',MODULE+'.query_halo_experiment','readout',str(n)],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[output],dependencies=dependencies,priority=33)


def single_thread():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def task(args):
    row,owned,halo,positive,initial,center,radius,lower,upper,affected=args
    start=time.monotonic();local,_,lc=improve(owned,positive,initial,center,radius,lower,upper)
    local_seconds=time.monotonic()-start;halo_start=time.monotonic()
    if affected:
        ghost,_,gc=improve(halo,positive,initial,center,radius,lower,upper)
    else:ghost=local.copy();gc=0
    halo_seconds=time.monotonic()-halo_start if affected else 0.
    positions=np.vstack([initial,local[-1],ghost[-1]])
    local_proxy=full_scores(owned,positions,positive);global_proxy=full_scores(halo,positions,positive)
    assert local_proxy[1]>=local_proxy[0] and global_proxy[2]>=global_proxy[0]
    return row,positions[1:],local_proxy,global_proxy,[lc,gc],time.monotonic()-start,[local_seconds,halo_seconds]


def place(count):
    n=int(count);start=time.monotonic();reg,name,fp,fit,p,world,anchors,a,placements=setup(n)
    cp=ROOT/'data/query-halo'/name/'complete.json';canary=read(cp);assert canary['eligible_for_optimization']
    h={k:array(v) for k,v in canary['arrays'].items()};owners=array(p['owner']);qo=owners[n:];owners=owners[:n]
    initial=placements[BASELINE][0];center=placements['micro_source10'][0]
    tasks=[];witness_args={}
    for cell in np.unique(qo):
        refs=np.flatnonzero(owners==cell);owned=np.asarray(world[refs])
        for row in np.flatnonzero(qo==cell):
            lo,hi=h['offsets'][row:row+2];indices=h['indices'][lo:hi]
            args=(row,owned,np.asarray(world[indices]),np.asarray(world[anchors[row]]),initial[row],center[row],
                  a['scale'][row],a['lower'][row],a['upper'][row],bool(h['ghost_counts'][row]))
            tasks.append(args)
            if row in [0,2048,4095]:witness_args[row]=args
    coords=np.empty((4096,2,2));local=np.empty((4096,3));global_proxy=np.empty((4096,3));counts=np.empty((4096,2),np.int64)
    seen=np.zeros(4096,bool);worker_seconds=0;arm_times=np.empty((4096,2))
    with mp.get_context('spawn').Pool(4,initializer=single_thread) as pool:
        for row,c,l,g,num,seconds,times in pool.imap_unordered(task,tasks,chunksize=8):
            assert not seen[row];seen[row]=True;coords[row]=c;local[row]=l;global_proxy[row]=g;counts[row]=num;worker_seconds+=seconds;arm_times[row]=times
    assert seen.all()
    unchanged=h['ghost_counts']==0;np.testing.assert_array_equal(coords[unchanged,0],coords[unchanged,1])
    for row,args in sorted(witness_args.items(),reverse=True):
        result=task(args);np.testing.assert_array_equal(result[1],coords[row]);np.testing.assert_array_equal(result[3],global_proxy[row])
        np.testing.assert_array_equal(full_scores(world,np.vstack([initial[row],coords[row]]),world[anchors[row]]),global_proxy[row])
    assert bind(fit['coordinates']['path'])==fit['coordinates']
    for index,method in enumerate(METHODS):
        result=coords[:,index];audit=Rectangles(p).audit(initial,result)
        assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
        out=ROOT/'placements'/name/method;out.mkdir(parents=True);path=out/'dev_queries.00000000-4096.npy';np.save(path,result)
        proxy=out/'owner-and-global-proxy.f64.npy';np.save(proxy,np.c_[local[:,0],local[:,index+1],global_proxy[:,0],global_proxy[:,index+1]])
        timing=out/'per-query-owner-and-halo-seconds.f64.npy';np.save(timing,arm_times)
        immutable(path.with_suffix('.json'),dict(status='complete',fit=bind(fp),coordinates=bind(path),method=method,
            registration=bind(paths(n)[2]),qualification=bind(QUAL),envelope=bind(cp),source_proxy=bind(proxy),
            owner_proxy_before=float(local[:,0].mean()),owner_proxy_after=float(local[:,index+1].mean()),
            global_positive_proxy_before=float(global_proxy[:,0].mean()),global_positive_proxy_after=float(global_proxy[:,index+1].mean()),
            containment=audit,reference_coordinates_unchanged=True,query_interactions=False,all_evaluated_queries_fitted=False,
            bitwise_independent_requests=True,independent_request_witnesses=[0,2048,4095],full_map_proxy_witnesses=True,
            selection_uses_global_evaluation_truth=False,baseline_placement=placements[BASELINE][1],trust_center=placements['micro_source10'][1],
            extra_sweeps=2,directions_per_sweep=8,proposed_candidates=int(counts[:,index].sum()),
            changed_queries=int(np.any(result!=initial,axis=1).sum()),
            unaffected_queries_copy_control=bool(index==1),source=bind(Path(__file__)),
            worker_seconds=worker_seconds,per_query_optimization_times=bind(timing),
            owner_optimization_worker_seconds=float(arm_times[:,0].sum()),
            ghost_only_optimization_worker_seconds=float(arm_times[:,1].sum()),
            halo_arm_including_shared_unaffected_queries_worker_seconds=float(arm_times[:,1].sum()+arm_times[unchanged,0].sum()),
            elapsed_seconds=time.monotonic()-start,
            timing_note='Combined elapsed includes both arms,envelope loading andreplays. Per-arm worker sums are not wall latencies. Halo reuses ownercontrol work for unaffected queries; common proxy andwitness overhead staysseparate.',completed_utc=now()))
    print('R15 placed',local.mean(axis=0).tolist(),global_proxy.mean(axis=0).tolist(),time.monotonic()-start,flush=True)


def readout(count):
    n=int(count);tag,prefix,rp,output=paths(n);reg=read(rp);name=reg['parent_name'];panel=reg['panel']
    comparison=ROOT/'reports'/(prefix+'-vs-matched-v1.json');d=read(comparison);record=d['records'][0]
    assert record['name']==CANDIDATE
    gb=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'];groups=array(gb)
    tile_records=[]
    for method in METHODS:
        p=ROOT/'tile-scores'/name/method/panel/'summary.json';t=read(p)
        tile_records.append((p,t,{k:array(t['arrays'][k]) for k in ['recall','coverage','eligible_reference_count','budget_labels']}))
    ca,ha=tile_records[0][2],tile_records[1][2]
    for key in ['coverage','eligible_reference_count','budget_labels']:np.testing.assert_array_equal(ca[key],ha[key])
    delta=ha['recall']-ca['recall'];cis=[bootstrap(delta[:,j],groups).tolist() for j in range(6)]
    gate=bool(record['differences'][0]>=.001 and record['ci95'][0][0]>0 and record['ci95'][2][0]>=-.005 and cis[0][0]>=-.002)
    immutable(output,dict(status='complete',registration=bind(rp),matched_comparison=bind(comparison),
        primary_global=record,tile_reports=[bind(p) for p,_,_ in tile_records],
        tile_differences=delta.mean(axis=0).tolist(),tile_ci95=cis,loading_and_coverage_identical=True,
        advance_to_4m=gate if n==1000000 else False,
        **({'four_million_replication_gate':gate} if n==4000000 else {}),
        uncertainty='2000pairedidentity-family draws; fixed references and public-development queries; pointwise intervals without method-selection or optimizer-seed adjustment.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('R15 gate',tag,gate,record['differences'][0],flush=True)


if __name__=='__main__':
    {'stage':stage,'canary':canary,'admit':admit,'place':place,'readout':readout}[sys.argv[1]](*sys.argv[2:])
