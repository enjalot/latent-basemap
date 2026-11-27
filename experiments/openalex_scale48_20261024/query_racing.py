"""R30: cheap insertion-only allocation experiment with matched sweep controls."""
from .common import *
from . import query_racing_core as core
from . import qualify_query_racing as qualification
from . import support_reference_transfer as matched
from . import reference_query_extension_score_v2 as scorer
from . import reference_voxel_evaluation as inherited
from . import dimensional_annealing_evaluation as existing
from . import query_voxel_search as tile_pair
from .reference_queries import context
from .stage_benchmarks import job
from experiments.openalex_windows_20261024.query_geometry_core import full_scores
from experiments.openalex_windows_20261024.scale_geometry import Rectangles
from experiments.openalex_windows_20261024.scale_readout import array
from .queue_phase_v11 import injected
import multiprocessing as mp
import numpy as np
import time
import sys

MASTER=ROOT/'registrations/round30-query-racing-v1.json'
QUAL=ROOT/'reports/query-racing-dispatch-qualification-v1.json'
BASE=ROOT/'reports/query-racing'
ARMS=core.ARMS
METHODS={a:'queryrace_'+a for a in ARMS}
BASELINE='querymultistart_ff4_s2'
INITIAL='querylines8_s2'
CASES=[(2,1000000),(4,1000000),(2,4000000),(4,4000000)]
GATES=dict(minimum_B15_gain=.001,minimum_B15_lower=0.,minimum_other_five_lower=-.002,minimum_tile_B15_lower=-.002)


def case(support,count):
    support,count=int(support),int(count);assert (support,count) in CASES
    p=matched.paths(support,count);key=f'support{support}m-ref{count//1000000}m';name=p['cold']
    return dict(support=support,count=count,key=key,name=name,fit=ROOT/'fits'/name/'fit.json',panel=p['panel'],
        registration=ROOT/'registrations/query-racing'/(key+'.json'),folder=BASE/key,
        gate=BASE/key/'gate.json')


def validate():
    q=read(qualification.QUAL);assert q['status']=='passed' and q['source']==bind(qualification.__file__)
    assert q['core']==bind(core.__file__)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if MASTER.exists():
        r=read(MASTER);assert r['source']==bind(Path(__file__)) and r['qualification']==bind(qualification.QUAL)
        assert r['dispatch_qualification']==bind(QUAL) and r['gates']==GATES
        for b in r['bound_sources']:assert bind(b['path'])==b


def validate_case(support,count):
    validate();c=case(support,count);r=read(c['registration'])
    assert r['master']==bind(MASTER) and r['parent_fit']==bind(c['fit'])
    assert r['query_methods']==list(METHODS.values()) and r['source']==bind(Path(__file__))
    return c,r


def single_thread():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1)


def task(args):
    rows,points,positives,initial,radii,lower,upper=args;records=[]
    for i,row in enumerate(rows):
        by_arm={}
        # Fixed row-based rotation spreads cache/order effects without randomness.
        order=np.roll(np.arange(len(ARMS)),-int(row)%len(ARMS))
        for index in order:
            arm=ARMS[index];wall=time.monotonic();cpu=time.process_time()
            result=core.optimize(points,positives[i],initial[i],radii[i],lower[i],upper[i],arm)
            result.update(wall_seconds=time.monotonic()-wall,cpu_seconds=time.process_time()-cpu)
            by_arm[arm]=result
        records.append((int(row),by_arm))
    return records


def place(support,count):
    c,reg=validate_case(support,count);start=time.monotonic();n=c['count'];name=c['name']
    _,_,fp,fit,p,world,anchors=context(name);assert bind(fp)==reg['parent_fit'] and fit['reference_count']==n
    prep_path=ROOT/'data/reference-only-queries'/name/'complete.json';prep=read(prep_path)
    assert prep['fit']==bind(fp);a={k:array(prep['arrays'][k]) for k in ['scale','lower','upper']}
    bp=existing.placement(c,INITIAL);baseline=read(bp)
    assert baseline['fit']==bind(fp) and baseline['bitwise_independent_requests'];initial=array(baseline['coordinates'])
    owner=array(p['owner']);qo=owner[n:];owner=owner[:n]
    assert len(qo)==4096 and (owner[anchors]==qo[:,None]).all()
    order=np.argsort(owner,kind='stable');sizes=np.bincount(owner);begin=np.r_[0,np.cumsum(sizes)[:-1]]
    tasks=[];witnesses=[];before=np.empty(4096)
    for cell in np.unique(qo):
        refs=order[begin[cell]:begin[cell]+sizes[cell]];points=np.asarray(world[refs]);queries=np.flatnonzero(qo==cell)
        for first in range(0,len(queries),16):
            rows=queries[first:first+16];positive=np.asarray(world[anchors[rows]])
            args=(rows,points,positive,initial[rows],a['scale'][rows],a['lower'][rows],a['upper'][rows]);tasks.append(args)
            for index,row in enumerate(rows):
                before[row]=full_scores(points,initial[row:row+1],positive[index])[0]
                if row in [0,2048,4095]:witnesses.append((args,index))
    fields={arm:dict(coordinates=np.empty((4096,2)),proxy=np.empty(4096),sweeps=np.empty(4096,np.int32),
        proposals=np.empty((4096,8,2),np.int64),seeds=np.full((4096,8),-1,np.int32),
        survivors=np.full((4096,8),-1,np.int32),first_scores=np.full((4096,8),np.nan),
        winning_start=np.empty(4096,np.int32),wall_seconds=np.empty(4096),cpu_seconds=np.empty(4096)) for arm in ARMS}
    seen=np.zeros(4096,bool)
    with mp.get_context('spawn').Pool(4,initializer=single_thread) as pool:
        for records in pool.imap_unordered(task,tasks,chunksize=1):
            for row,values in records:
                assert not seen[row];seen[row]=True
                for arm,value in values.items():
                    out=fields[arm];k=len(value['seed_indices']);out['coordinates'][row]=value['coordinates']
                    out['proxy'][row]=value['proxy'];out['sweeps'][row]=value['sweeps'];out['proposals'][row]=0
                    out['proposals'][row,:k]=value['proposals'];out['seeds'][row,:k]=value['seed_indices']
                    out['survivors'][row,:len(value['survivors'])]=value['survivors']
                    out['first_scores'][row,:k]=value['first_scores'];out['winning_start'][row]=value['winner']
                    for key in ['wall_seconds','cpu_seconds']:out[key][row]=value[key]
    assert seen.all()
    for arm in ARMS:assert (fields[arm]['proxy']>=before).all()
    for arm in ['uniform6','halving8to4']:assert (fields['uniform8']['proxy']>=fields[arm]['proxy']).all()
    for args,index in witnesses[::-1]:
        row=args[0][index];single=(np.array([row]),args[1],*[v[index:index+1] for v in args[2:]])
        result=task(single)[0][1]
        for arm,value in result.items():
            out=fields[arm];k=len(value['seed_indices'])
            for key in ['coordinates','proxy','sweeps']:np.testing.assert_array_equal(out[key][row],value[key])
            np.testing.assert_array_equal(out['seeds'][row,:k],value['seed_indices'])
            np.testing.assert_array_equal(out['proposals'][row,:k],value['proposals'])
            np.testing.assert_array_equal(out['survivors'][row,:len(value['survivors'])],value['survivors'])
    assert bind(fit['coordinates']['path'])==fit['coordinates'] and bind(fit['query_source15']['path'])==fit['query_source15']
    outputs={}
    for arm in ARMS:
        method=METHODS[arm];out=fields[arm];value=out['coordinates'];audit=Rectangles(p).audit(initial,value)
        assert audit['finite'] and audit['ownership_violations']==audit['outside_original_bounds']==0
        folder=ROOT/'placements'/name/method;folder.mkdir(parents=True)
        path=folder/'dev_queries.00000000-4096.npy';assert not path.exists();np.save(path,value)
        auxiliary={}
        for key,values in [('proxy',np.c_[before,out['proxy']]),*[(k,v) for k,v in out.items() if k not in ['coordinates','proxy']]]:
            ap=folder/(key+'.npy');np.save(ap,values);auxiliary[key]=bind(ap)
        rp=path.with_suffix('.json')
        immutable(rp,dict(status='complete',fit=bind(fp),coordinates=bind(path),method=method,arm=arm,
            registration=bind(c['registration']),qualification=bind(qualification.QUAL),core=bind(core.__file__),
            source=bind(Path(__file__)),baseline_placement=bind(bp),preparation=bind(prep_path),
            query_interactions=False,all_evaluated_queries_fitted=False,shared_model_parameters_fitted=False,
            reference_coordinates_unchanged=True,density_shape_and_tissue_reference_arrays_unchanged=True,
            source_anchor_lookup_reused=True,selection_uses_global_evaluation_truth=False,
            bitwise_independent_requests=True,independent_request_witnesses=[0,2048,4095],
            full_owner_before_and_after_replay_all_queries=True,containment=audit,arrays=auxiliary,
            source_proxy_before=float(before.mean()),source_proxy_after=float(out['proxy'].mean()),
            mean_sweeps=float(out['sweeps'].mean()),mean_proposals=float(out['proposals'].sum((1,2)).mean()),
            method_cpu_seconds=float(out['cpu_seconds'].sum()),method_worker_wall_seconds=float(out['wall_seconds'].sum()),
            method_cpu_quantiles=np.quantile(out['cpu_seconds'],[0,.5,.95,1]).tolist(),
            method_wall_quantiles=np.quantile(out['wall_seconds'],[0,.5,.95,1]).tolist(),
            changed_queries=int(np.any(value!=initial,axis=1).sum()),
            movement_over_map15_scale_quantiles=np.quantile(np.linalg.norm(value-initial,axis=1)/a['scale'],[0,.5,.95,1]).tolist(),
            elapsed_seconds=time.monotonic()-start,timing_note='Shared three-arm run; per-arm compute timers rotate order by query ID. Reused source lookup/preparation excluded; not isolated end-to-end latency.',completed_utc=now()))
        outputs[arm]=bind(rp)
    immutable(c['folder']/'placements.json',dict(status='complete',registration=bind(c['registration']),placements=outputs,completed_utc=now()))
    print('R30 insertion complete',c['key'],{a:float(fields[a]['proxy'].mean()) for a in ARMS},flush=True)


def score(support,count,arm):
    c,reg=validate_case(support,count);method=METHODS[arm];p=read(existing.placement(c,method))
    assert p['registration']==bind(c['registration']) and p['qualification']==bind(qualification.QUAL)
    def annotated(path,value):
        identity=dict(value['identity'],source_support_rows=c['support']*1000000,fitted_reference_count=c['count'],
            dimension=2,root_hierarchy_recipe='direct512METIS',training_rows_field_semantics='Fitted references; source support is separate.')
        write(path,dict(value,identity=identity,source_support_rows=c['support']*1000000,
            query_racing=bind(MASTER),numerical_scorer_unchanged=True,score_adapter=bind(Path(__file__))))
    f=injected(scorer.run,write=annotated);assert f.__code__ is scorer.run.__code__
    f(c['registration'],c['name'],method)


def readout(support,count):
    c,reg=validate_case(support,count);cp=c['folder']/'vs-four-start.json';comparison=read(cp)
    assert comparison['control']==bind(inherited.score_path(c,BASELINE))
    assert len(comparison['records'])==len(ARMS)
    groups=array(read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups'])
    outcomes=[]
    for arm in ARMS:
        record=next(r for r in comparison['records'] if r['name']==arm)
        assert record['score']==bind(inherited.score_path(c,METHODS[arm]))
        tile=tile_pair.paired_tile(inherited.tile_path(c,BASELINE),inherited.tile_path(c,METHODS[arm]),groups)
        checks=dict(B15_mean=record['differences'][0]>=GATES['minimum_B15_gain'],
            B15_lower=record['ci95'][0][0]>GATES['minimum_B15_lower'],
            **{f'budget_{j}_lower':record['ci95'][j][0]>=GATES['minimum_other_five_lower'] for j in range(1,6)},
            tile_B15_lower=tile['ci95'][0][0]>=GATES['minimum_tile_B15_lower'])
        outcomes.append(dict(arm=arm,gate_passed=all(checks.values()),gate_components=checks,
            global_comparison=record,tile_comparison=tile))
    immutable(c['gate'],dict(status='complete',registration=bind(c['registration']),master=bind(MASTER),
        support_rows=c['support']*1000000,reference_rows=c['count'],comparison=bind(cp),records=outcomes,
        any_candidate_passed=any(r['gate_passed'] for r in outcomes),
        reference_density_shape_and_tissue_unchanged=True,loading_and_coverage_identical=True,
        uncertainty='Pointwise paired public-development identity-family intervals; no adaptive-selection, multiplicity or optimizer-seed correction.',
        source=bind(Path(__file__)),completed_utc=now()))
    print('R30 gates',c['key'],{r['arm']:r['gate_passed'] for r in outcomes},flush=True)


def close_initial():
    validate();c=case(2,1000000);r=read(c['gate']);assert r['master']==bind(MASTER)
    immutable(BASE/'transfer-admitted.json',dict(status='complete',registration=bind(MASTER),gate=bind(c['gate']),
        transfer_admitted=r['any_candidate_passed'],passing_candidates=[v['arm'] for v in r['records'] if v['gate_passed']],
        roster=CASES[1:] if r['any_candidate_passed'] else [],
        policy='If any frozen candidate passes, transfer all three arms to all remaining matched cells; do not select one arm or suppress a failed scale. No8M.',completed_utc=now()))


def comparison_job(c,key,control,candidates):
    rp=ROOT/'registrations/query-racing'/(c['key']+'-'+key+'.json');out=c['folder']/(key+'.json')
    immutable(rp,dict(control=str(control),candidates={k:str(v) for k,v in candidates.items()},output=str(out),master=bind(MASTER)))
    job('r30-'+c['key']+'-'+key,[PYTHON,'-m',MODULE+'.reference_comparison',rp],
        seconds=300,threads=2,memory=6,disk=.02,outputs=[out],dependencies=[rp,control,*candidates.values()],priority=35)
    return out


def stage(support,count):
    validate();c=case(support,count)
    if (c['support'],c['count'])!=CASES[0]:
        decision=read(BASE/'transfer-admitted.json');assert decision['transfer_admitted'] and decision['registration']==bind(MASTER)
    fit=read(c['fit']);assert fit['reference_count']==fit['fitted_rows']==c['count'] and fit['dimension']==2
    p=read(fit['partition']['path']);assert read(p['original_teacher']['path'])['training_rows']==c['support']*1000000
    assert not fit['query_interactions'];assert all(not existing.placement(c,m).exists() for m in METHODS.values())
    immutable(c['registration'],dict(status='registered',master=bind(MASTER),qualification=bind(qualification.QUAL),
        parent_name=c['name'],parent_fit=bind(c['fit']),query_methods=list(METHODS.values()),primary_method=METHODS['halving8to4'],
        baseline=BASELINE,initial=INITIAL,reference_count=c['count'],source_support_rows=c['support']*1000000,
        panel=c['panel'],source=bind(Path(__file__)),registered_utc=now()))
    job('r30-'+c['key']+'-place',[PYTHON,'-m',MODULE+'.query_racing','place',support,count],
        seconds=1200,threads=4,memory=8 if c['count']==4000000 else 6,disk=.04,
        outputs=[c['folder']/'placements.json',*[existing.placement(c,m) for m in METHODS.values()]],
        dependencies=[MASTER,QUAL,qualification.QUAL,c['registration'],existing.placement(c,INITIAL)],priority=38)
    tile_outputs=[inherited.tile_path(c,BASELINE)]
    for arm,method in METHODS.items():
        sp=inherited.score_path(c,method);tp=inherited.tile_path(c,method);ep=ROOT/'reports/source-excess'/c['name']/(method+'.json')
        job('r30-'+c['key']+'-'+arm+'-score',[PYTHON,'-m',MODULE+'.query_racing','score',support,count,arm],
            gpu=True,seconds=300,threads=4,memory=16 if c['count']==4000000 else 8,disk=.03,
            outputs=[sp],dependencies=[existing.placement(c,method),qualification.QUAL],priority=27)
        job('r30-'+c['key']+'-'+arm+'-tile',[PYTHON,'-m',MODULE+'.tile_retrieval',sp],
            seconds=600,threads=4,memory=12 if c['count']==4000000 else 6,disk=.03,
            outputs=[tp],dependencies=[sp],priority=35)
        job('r30-'+c['key']+'-'+arm+'-excess',[PYTHON,'-m',MODULE+'.source_excess',sp,ep],
            seconds=300,threads=2,memory=4,disk=.01,outputs=[ep],dependencies=[sp],priority=35)
        tile_outputs.append(tp)
    cp=comparison_job(c,'vs-four-start',inherited.score_path(c,BASELINE),{a:inherited.score_path(c,m) for a,m in METHODS.items()})
    comparison_job(c,'vs-uniform6',inherited.score_path(c,METHODS['uniform6']),
        {a:inherited.score_path(c,METHODS[a]) for a in ['halving8to4','uniform8']})
    comparison_job(c,'uniform8-vs-race',inherited.score_path(c,METHODS['halving8to4']),
        {'uniform8':inherited.score_path(c,METHODS['uniform8'])})
    job('r30-'+c['key']+'-readout',[PYTHON,'-m',MODULE+'.query_racing','readout',support,count],
        seconds=300,threads=2,memory=4,disk=.02,outputs=[c['gate']],dependencies=[cp,*tile_outputs],priority=35)
    if (c['support'],c['count'])==CASES[0]:
        job('r30-initial-transfer-decision',[PYTHON,'-m',MODULE+'.query_racing','close_initial'],
            seconds=120,threads=1,memory=2,disk=.01,outputs=[BASE/'transfer-admitted.json'],dependencies=[c['gate']],priority=36)
    immutable(c['folder']/'staged.json',dict(status='complete',registration=bind(c['registration']),completed_utc=now()))
    print('R30 staged',c['key'],flush=True)


def register():
    validate();q=read(QUAL);assert q['status']=='passed' and q['producer']==bind(Path(__file__))
    immutable(MASTER,dict(status='registered',round=30,source=bind(Path(__file__)),qualification=bind(qualification.QUAL),
        dispatch_qualification=bind(QUAL),core=bind(core.__file__),arms=ARMS,query_methods=METHODS,primary_method=METHODS['halving8to4'],
        gates=GATES,initial_case=CASES[0],conditional_cases=CASES[1:],
        hypothesis='Dispersed starts improve query insertion. Allocate a fixed number of eight-direction sweeps to more first passes and fewer second passes, using the same source-only rank objective.',
        procedure='Uniform6 runs two sweeps for each of six farthest-first anchors (12 sweeps). Halving8to4 runs one sweep for eight anchors, keeps the four largest exact owner-source15 scores with traversal-index ties, and gives these a second phase-correct sweep (12). Uniform8 gives all eight two sweeps (16) as an unpruned quality/cost control. All retain the original two-sweep single-start result on exact score ties. Duplicate anchors may reduce actual work. Every arm runs separately, with row-determined rotated execution order.',
        unchanged='Reference coordinates, owners, physical bounds, source15 anchor lookup, trust radius, eight directions per sweep, exact tie-aware objective and independent query identities.',
        cost='Equal maximum sweeps is not equal proposals or runtime. Retain actual sweeps/proposals and per-arm CPU/wall timers, shared preparation and scheduler costs. The original four-start comparator has eight sweeps. No equal-runtime or end-to-end latency claim.',
        metrics='All six global budgets, paired tile-B15/loading/coverage, query tails/cohorts, source-distance excess, broad geometry, region purity and inverse candidate budgets. Reference density/tissue/shape remain exactly unchanged and reuse the parent.',
        transfer='Any candidate passing all initial guards admits every candidate at all three remaining matched support/reference cells. Retain all failures and all pairwise controls; no8M extension.',
        literature=dict(citation='Jamieson and Talwalkar (2016), Non-stochastic Best Arm Identification and Hyperparameter Optimization',
            url='https://proceedings.mlr.press/v51/jamieson16.html',
            adaptation='Two-stage successive halving of deterministic query-start search trajectories. A rank plateau and early elimination can discard a better late trajectory; the paper\'s convergence/efficiency claims are not assumed here.'),
        uncertainty='Exploratory public-development experiment after prior rounds. Pointwise intervals do not adjust for adaptive selection, three candidate tests, seeds or datasets.',
        bound_sources=[bind(m.__file__) for m in [scorer,inherited,existing,tile_pair,matched]],
        protected_roles_opened=False,no_new_reference_fit=True,registered_utc=now()))
    stage(2,1000000)


def support_pairs():
    validate();decision=read(BASE/'transfer-admitted.json');assert decision['transfer_admitted']
    assert all((case(s,n)['folder']/'staged.json').exists() for s,n in CASES)
    outputs=[]
    for count in [1000000,4000000]:
        a,b=case(2,count),case(4,count)
        for arm,method in [('four_start',BASELINE),*METHODS.items()]:
            key=f'ref{count//1000000}m-'+arm
            shell=dict(key='support-effect-'+key,folder=BASE/'support-effects')
            outputs.append(comparison_job(shell,key,inherited.score_path(a,method),{key:inherited.score_path(b,method)}))
    immutable(BASE/'support-contrasts-staged.json',dict(status='complete',registration=bind(MASTER),
        comparisons=list(map(str,outputs)),all_arms_and_both_reference_populations=True,completed_utc=now()))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
