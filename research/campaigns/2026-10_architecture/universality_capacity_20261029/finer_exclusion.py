"""H24D draft: exact retained-target versus exclusion decomposition."""
from .common import *
from . import finer_support as parent, capacity_dimension
from .jobs import spec, enqueue
from .scheduler_v3 import admission_lock, campaign_disk_used
from .operational import contract
from experiments.universality_capacity_20261028 import profiles
import numpy as np
import shutil, sys, time

REG=ROOT/'registrations/hierarchy-finer-exclusion-v1.json'
QUAL=ROOT/'reports/hierarchy-finer-exclusion-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-finer-exclusion-enrollment-v1.json'
EXPERIMENT='UC-B2-H24D-finer-exclusion-v1'


def directory(ds):return ROOT/'hierarchy'/ds/'finer-exclusion-v1'


def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def decompose(coarse,fine):
    for k in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels','requested_budget'):
        assert np.array_equal(coarse[k],fine[k]),k
    n=len(coarse['query_ids']);q=np.repeat(np.arange(n),np.diff(coarse['truth_offsets']));w=coarse['truth_weights']/15
    assert np.allclose(np.bincount(q,weights=w,minlength=n),1,atol=1e-12,rtol=0)
    old=coarse['rank_strictly_closer']>=0;shared=fine['rank_strictly_closer']>=0
    assert np.all(~shared|old),'Fine eligibility must be a subset of coarse eligibility'
    lost=old & ~shared
    budgets=np.asarray(coarse['requested_budget'])
    if budgets.ndim==1:budgets=np.broadcast_to(budgets,(n,len(budgets)))
    def aggregate(a):return np.bincount(q,weights=w*a,minlength=n)
    def credits(v,eligible):
        assert np.all(v['rank_tie_count'][eligible]>0)
        a=np.zeros((len(q),budgets.shape[1]),np.float64)
        a[eligible]=np.clip((budgets[q[eligible]]-v['rank_strictly_closer'][eligible,None])/v['rank_tie_count'][eligible,None],0,1)
        reconstructed=np.stack([aggregate(a[:,i]) for i in range(a.shape[1])],axis=1)
        assert np.allclose(reconstructed,v['recall'],atol=1e-12,rtol=0)
        assert np.allclose(aggregate(eligible),v['coverage'],atol=1e-12,rtol=0)
        return a
    b,a=credits(coarse,old),credits(fine,shared)
    shared_mass,lost_mass=aggregate(shared),aggregate(lost)
    assert np.allclose(lost_mass,coarse['coverage']-fine['coverage'],atol=1e-12,rtol=0)
    terms={k:[] for k in ('shared_before','shared_after','shared_gain','shared_loss','exclusion_loss','net_change','unrecovered_excluded_mass')}
    for i in range(a.shape[1]):
        delta=(a[:,i]-b[:,i])*shared
        values=dict(shared_before=aggregate(b[:,i]*shared),shared_after=aggregate(a[:,i]*shared),shared_gain=aggregate(np.maximum(delta,0)),shared_loss=aggregate(np.maximum(-delta,0)),exclusion_loss=aggregate(b[:,i]*lost))
        values['net_change']=values['shared_gain']-values['shared_loss']-values['exclusion_loss']
        values['unrecovered_excluded_mass']=lost_mass-values['exclusion_loss']
        assert np.allclose(values['net_change'],fine['recall'][:,i]-coarse['recall'][:,i],atol=1e-12,rtol=0)
        assert np.all(values['unrecovered_excluded_mass']>=-1e-12)
        for k,value in values.items():terms[k].append(value)
    terms={k:np.stack(v,axis=1) for k,v in terms.items()}
    names=['shared_eligible_source_mass','newly_excluded_source_mass']+[k+':'+str(label) for k in terms for label in coarse['budget_labels']]
    matrix=np.c_[shared_mass,lost_mass,*terms.values()]
    return dict(features=matrix,feature_names=names,shared_mass=shared_mass,lost_mass=lost_mass,**terms)


def qualify():
    registry();common=dict(query_ids=np.array([91,92]),query_families=np.array([7,8]),truth_offsets=np.array([0,2,4]),truth_ids=np.array([1,2,3,4]),truth_weights=np.full(4,7.5),budget_labels=np.array(['B1','B2','B15']),requested_budget=np.tile([1,2,15],(2,1)))
    coarse=dict(common,rank_strictly_closer=np.array([0,1,4,0]),rank_tie_count=np.ones(4,int),coverage=np.ones(2),recall=np.array([[.5,1,1],[.5,.5,1]]))
    fine=dict(common,rank_strictly_closer=np.array([0,-1,0,-1]),rank_tie_count=np.array([1,0,1,0]),coverage=np.full(2,.5),recall=np.full((2,3),.5))
    v=decompose(coarse,fine);assert np.array_equal(v['exclusion_loss'],[[0,.5,.5],[.5,.5,.5]]) and np.array_equal(v['shared_gain'],[[0,0,0],[.5,.5,0]]) and np.array_equal(v['shared_loss'],np.zeros((2,3)))
    common=dict(query_ids=np.array([93]),query_families=np.array([9]),truth_offsets=np.array([0,2]),truth_ids=np.array([5,6]),truth_weights=np.full(2,7.5),budget_labels=np.array(['B1','B2','B15']),requested_budget=np.array([[1,2,15]]))
    coarse=dict(common,rank_strictly_closer=np.array([1,-1]),rank_tie_count=np.array([4,0]),coverage=np.array([.5]),recall=np.array([[0,.125,.5]]))
    fine=dict(common,rank_strictly_closer=np.array([0,-1]),rank_tie_count=np.array([2,0]),coverage=np.array([.5]),recall=np.array([[.25,.5,.5]]))
    v=decompose(coarse,fine);assert np.array_equal(v['shared_gain'],[[.25,.375,0]]) and np.array_equal(v['lost_mass'],[0])
    reverse=decompose(fine,coarse);assert np.array_equal(reverse['shared_loss'],[[.25,.375,0]])
    invalid=dict(fine,rank_strictly_closer=np.array([-1,0]),rank_tie_count=np.array([0,1]))
    try:decompose(coarse,invalid)
    except AssertionError:pass
    else:raise AssertionError('Non-nested eligibility was not rejected')
    immutable(QUAL,dict(status='passed',registration=bind(REG),hand_calculated_exclusion_and_cancellation=True,fractional_tie_gain_and_loss=True,non_nested_eligibility_rejected=True,scope='Algebra qualification using hand-calculated recalls. No new map ranks, scientific replicate or development outcomes.',completed_utc=now()))


def run(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True);records=[]
    for name,inp in r['inputs'][ds].items():
        pr=[read(checked(inp[k])) for k in ('coarse','fine')];coarse,fine=[dict(np.load(checked(p['per_query']))) for p in pr]
        for k in ('query_owner','boundary','overview_boundary'):assert np.array_equal(coarse[k],fine[k])
        assert np.array_equal(fine['fine_owner']//4,coarse['query_owner'])
        assert np.all(fine['eligible_reference_count']<=coarse['eligible_reference_count'])
        v=decompose(coarse,fine);cohorts=dict(all=np.arange(len(coarse['query_ids'])),source_boundary=np.flatnonzero(coarse['boundary']),source_interior=np.flatnonzero(~coarse['boundary']),overview_boundary=np.flatnonzero(coarse['overview_boundary']),overview_interior=np.flatnonzero(~coarse['overview_boundary']))
        gs={k:profiles.mean_intervals(v['features'][ix],coarse['query_families'][ix]) for k,ix in cohorts.items() if len(ix)>=30}
        path=out/(name+'.npz');np.savez_compressed(path,query_ids=coarse['query_ids'],query_families=coarse['query_families'],**{k:x for k,x in v.items() if isinstance(x,np.ndarray)})
        records.append(dict(name=name,inputs=inp,per_query=bind(path),feature_names=v['feature_names'],groups=gs,nested_eligibility_and_all_recall_identities=True,scope='Shared-target rank changes combine changed local geometry and candidate competition; the decomposition does not isolate either cause alone.'))
    immutable(out/'complete.json',dict(status='complete',registration=bind(REG),dataset=ds,cells=records,validity='Exact stored canonical queries, families, targets, weights and full-population budgets; nested16/64 eligibility and per-query fractional-tie recall reconstruction within1e-12.',mechanism='Decompose finer-minus-coarse quality into gains/losses on targets still eligible and lost coarse recovery on newly excluded targets. Fitted geometry and competitor counts change jointly within the shared-target term.',utility='Explanatory diagnostic of already measured quality. Full-source denominators and original gates unchanged.',promotion='Not assessed',uncertainty='Paired2000family conditional intervals for1024exposed families/fixed fits; no fit/draw or simultaneous inference. No new promotion or useful-effect gate.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    assert not REG.exists();pr=parent.registry();inputs={}
    for ds in ('openalex','monet'):
        inputs[ds]={}
        for pop in ('1000000','4000000'):
            base=pr['inputs'][ds]['baseline_profiles'][pop]
            for support,coarse,fine in [('65536',base['small16'],base['small64']),('262144',base['large16_dense'],bind(parent.directory(ds)/(pop+'-dense.json')))]:
                for b in (coarse,fine):assert read(checked(b))['status']=='complete'
                inputs[ds][f'r{pop}-a{support}']=dict(coarse=coarse,fine=fine)
    paths=list(dict.fromkeys([__file__,profiles.__file__,*[b['path'] for b in pr['sources']]]));jobs=[dict(id='59-finer-exclusion-qualify',args=['qualify'],seconds=120,threads=2,memory=2,disk=.002,gpu=False,outputs=[str(QUAL)])]
    for ds in inputs:jobs.append(dict(id='59-finer-exclusion-'+ds,args=['run',ds],seconds=180,threads=2,memory=4,disk=.004,gpu=False,outputs=[str(directory(ds)/'complete.json')]))
    with admission_lock(ROOT):
        f=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[read(checked(read(p)['spec'])) for p in (ROOT/'queue').glob('*.json') if not (ROOT/'jobs'/p.stem/'receipt.json').exists()];peak=actual+sum(j['disk_gib'] for j in pending)+.03+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60 and shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        serial=sum(j['seconds']+20 for j in [*pending,*jobs]);assert datetime.now(timezone.utc).timestamp()+serial<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(parent.REG),sources=[bind(p) for p in paths],inputs=inputs,stages=jobs,
            hypothesis='Finer windows can improve recovery on retained targets while losing total quality through additional exclusions. H24 OpenAlex4M does not resolve a tight benefit and loses broad recovery even with262k support; stored per-target credits distinguish exclusion penalties from shared-target ranking changes. Both datasets, both supports and both1M/4M current populations are fixed here, regardless of sign.',
            roles='Same1024exposed density families and full-source targets. Only existing stored rank arrays; no source vectors, new ranking, fit, graph, queries, datasets or confirmation.',
            analysis='At all six original budgets, reconstruct fractional-tie recall exactly. Fine eligibility must be a subset of coarse. Net fine-minus-coarse recovery equals shared-target gains minus shared-target losses minus previously recovered mass newly excluded. Retain unrecovered excluded mass, original source/overview boundary cohorts and conditional family intervals.',
            limits='This accounting decomposition is not a causal isolation of new geometry versus a smaller competing pool. Conditional eligible-target summaries do not replace full-source quality. No new usefulness or promotion gate; original H18/H24 gates remain unchanged.',
            stopping='One120s algebra qualification and one180s analysis per dataset. Identity, nesting or reconstruction failure invalidates that analysis. No reranking, recipe sweep or automatic retry.',forecast=dict(**f,new_storage_gib_bound=.03,actual_storage_gib=actual,prospective_storage_with_all_reservations_and_closeout_gib=peak,all_older_and_new_stages_serial_seconds=serial)))
        for d in jobs:
            j=spec(d['id'],MODULE+'.finer_exclusion',d['args'],threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],outputs=d['outputs'],card='U8',experiment=EXPERIMENT,registration=REG,sources=paths,category='diagnostic');j['research_phase']='larger_followup';deps=[dict(path=str(ENROLLED),status='complete')]
            if d['args'][0]=='run':deps.append(dict(path=str(QUAL),status='passed'))
            enqueue(j,deps)
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],created_utc=now()))
    print(json.dumps(read(REG)['forecast'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
