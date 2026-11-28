"""Bounded H15 diagnostic: newly visible target gain versus old-target crowding."""
from .common import *
from . import overlap_ranking as parent,capacity_dimension
from .jobs import spec,enqueue
from experiments.universality_capacity_20261028 import profiles
import numpy as np
import sys,time

REG=ROOT/'registrations/hierarchy-overlap-gain-loss-v1.json'
QUAL=ROOT/'reports/hierarchy-overlap-gain-loss-qualification-v1.json'
ENROLLED=ROOT/'audits/hierarchy-overlap-gain-loss-enrollment-v1.json'
EXPERIMENT='UC-B2-H15D-overlap-gain-loss-v1'


def directory(ds):return ROOT/'hierarchy'/ds/'overlap-gain-loss-v1'
def registry():
    r=read(REG)
    for b in r['sources']:checked(b)
    return r


def decompose(before,after):
    for k in ('query_ids','query_families','truth_offsets','truth_ids','truth_weights','budget_labels','requested_budget'):
        assert np.array_equal(before[k],after[k]),k
    old=before['rank_strictly_closer']>=0;visible=after['rank_strictly_closer']>=0;new=visible & ~old
    assert np.all(~old|visible)
    assert np.all(after['rank_strictly_closer'][old]>=before['rank_strictly_closer'][old])
    assert np.all(after['rank_tie_count'][old]>=before['rank_tie_count'][old])
    n=len(before['query_ids']);q=np.repeat(np.arange(n),np.diff(before['truth_offsets']));w=before['truth_weights']/15
    budgets=np.asarray(before['requested_budget'])
    if budgets.ndim==1:budgets=np.broadcast_to(budgets,(n,len(budgets)))
    gain=[];loss=[]
    for column in range(budgets.shape[1]):
        fractions=[]
        for v,ok in ((before,old),(after,visible)):
            a=np.zeros(len(q),np.float64)
            a[ok]=np.clip((budgets[q[ok],column]-v['rank_strictly_closer'][ok])/v['rank_tie_count'][ok],0,1)
            fractions.append(a)
        b,a=fractions;assert np.all(a[old]<=b[old]+1e-12)
        gain.append(np.bincount(q,weights=w*a*new,minlength=n));loss.append(np.bincount(q,weights=w*(b-a)*old,minlength=n))
    gain=np.stack(gain,axis=1);loss=np.stack(loss,axis=1);mass=np.bincount(q,weights=w*new,minlength=n)
    assert np.allclose(mass,after['coverage']-before['coverage'],atol=1e-12,rtol=0)
    assert np.allclose(gain-loss,after['recall']-before['recall'],atol=1e-12,rtol=0)
    assert np.all(gain>=-1e-12) and np.all(loss>=-1e-12) and np.all(gain<=mass[:,None]+1e-12)
    matrix=np.c_[mass,gain,loss,gain-loss,mass[:,None]-gain]
    names=['newly_visible_source_mass']+[group+':'+str(label) for group in ('new_target_gain','old_target_loss','net_change','unrecovered_new_mass') for label in before['budget_labels']]
    return dict(new=new,query_index=q,weights=w,new_mass=mass,new_gain=gain,old_loss=loss,features=matrix,feature_names=names)


def qualify():
    registry();labels=np.array(['B1','B2','B15','B250','B2000','B3000']);budgets=np.tile([1,2,15,250,2000,3000],(2,1))
    common=dict(query_ids=np.array([91,92]),query_families=np.array([7,8]),truth_offsets=np.array([0,2,4]),truth_ids=np.array([1,2,3,4]),truth_weights=np.full(4,7.5),budget_labels=labels,requested_budget=budgets)
    before=dict(common,rank_strictly_closer=np.array([0,-1,0,-1]),rank_tie_count=np.array([1,0,1,0]),coverage=np.full(2,.5),recall=np.full((2,6),.5))
    after=dict(common,rank_strictly_closer=np.array([1,0,0,5000]),rank_tie_count=np.ones(4,int),coverage=np.ones(2),recall=np.array([[.5,1,1,1,1,1],[.5,.5,.5,.5,.5,.5]]))
    v=decompose(before,after)
    assert np.array_equal(v['new_mass'],[.5,.5])
    assert np.array_equal(v['new_gain'],[[.5]*6,[0]*6])
    assert np.array_equal(v['old_loss'],[[.5,0,0,0,0,0],[0]*6])
    tie_common=dict(query_ids=np.array([93]),query_families=np.array([9]),truth_offsets=np.array([0,2]),truth_ids=np.array([5,6]),truth_weights=np.full(2,7.5),budget_labels=labels,requested_budget=budgets[:1])
    tb=dict(tie_common,rank_strictly_closer=np.array([0,-1]),rank_tie_count=np.array([2,0]),coverage=np.array([.5]),recall=np.array([[.25,.5,.5,.5,.5,.5]]))
    ta=dict(tie_common,rank_strictly_closer=np.array([0,0]),rank_tie_count=np.array([3,3]),coverage=np.array([1.]),recall=np.array([[1/3,2/3,1,1,1,1]]))
    t=decompose(tb,ta)
    assert np.allclose(t['new_gain'],[[1/6,1/3,.5,.5,.5,.5]],atol=1e-15,rtol=0)
    assert np.allclose(t['old_loss'],[[1/12,1/6,0,0,0,0]],atol=1e-15,rtol=0)
    immutable(QUAL,dict(status='passed',registration=bind(REG),synthetic_cancellation_and_distant_target_cases=True,fractional_map_tie_case=True,full_mass_and_net_recall_identities=True,scope='Hand-computable algebra checks; qualified exact rank arrays are inherited, no new ranking implementation.',completed_utc=now()))


def weighted_quantiles(values,weights):
    order=np.argsort(values,kind='stable');value=values[order];weight=weights[order];cum=np.cumsum(weight);levels=np.array([0,.1,.5,.9,.99,1.])
    if not len(value):return None
    return value[np.minimum(np.searchsorted(cum,levels*cum[-1],side='left'),len(value)-1)].tolist()


def run(ds):
    start=time.monotonic();r=registry();assert read(QUAL)['status']=='passed';out=directory(ds);out.mkdir(parents=True,exist_ok=True);cells=[]
    for name,pair in r['inputs'][ds].items():
        records=[read(checked(pair[k])) for k in ('before','after')];before,after=[dict(np.load(checked(v['per_query']))) for v in records];v=decompose(before,after)
        cohorts=dict(all=np.arange(len(before['query_ids'])),overview_boundary=np.flatnonzero(before['boundary']),overview_interior=np.flatnonzero(~before['boundary']))
        groups={key:profiles.mean_intervals(v['features'][ix],before['query_families'][ix]) for key,ix in cohorts.items() if len(ix)>=30}
        new=v['new'];lower=after['rank_strictly_closer'][new]+1;upper=after['rank_strictly_closer'][new]+after['rank_tie_count'][new];weight=v['weights'][new]
        rank_scope=dict(target_rows=int(new.sum()),queries_with_new_mass=int((v['new_mass']>0).sum()),
            total_new_source_mass=float(v['new_mass'].sum()),rank_lower_quantiles=weighted_quantiles(lower,weight),rank_upper_quantiles=weighted_quantiles(upper,weight),
            quantile_levels=[0,.1,.5,.9,.99,1],source_mass_weighted_new_rank_lower_above2000=float(weight[lower>2000].sum()/weight.sum()) if weight.sum() else None,
            scope='Descriptive source-mass-weighted target rank interval quantiles among newly visible targets. Not query quantiles, fit uncertainty or a new gate.')
        path=out/(name+'.npz');np.savez_compressed(path,query_ids=before['query_ids'],query_families=before['query_families'],features=v['features'],new_mass=v['new_mass'],new_target_gain=v['new_gain'],old_target_loss=v['old_loss'])
        cells.append(dict(name=name,inputs=pair,per_query=bind(path),feature_names=v['feature_names'],groups=groups,new_target_ranks=rank_scope,
            full_mass_and_net_recall_identity=True,original_targets_rank_monotonicity=True))
    immutable(out/'complete.json',dict(status='complete',registration=bind(REG),dataset=ds,cells=cells,
        validity='Same exact stored queries,source targets,weights,full-population budgets and fixed shared coordinates. Candidate expansion retains old targets; all net changes decompose exactly within1e-12.',
        mechanism='Distinguish unrecovered newly visible target mass from cancellation by extra competition on previously visible targets. Rank location alone does not prove why the learned geometry separates those points.',
        utility='No new quality improvement,fit or serving result. Diagnostic explains the already measured named frame/visibility tradeoff.',promotion='Not assessed',
        uncertainty='Conditional2000family intervals for means of per-query mass/gain/loss; target-weighted rank quantiles are descriptive. Existing4096exposed developmentfamilies only.',elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def register():
    from .scheduler_v3 import admission_lock,campaign_disk_used
    from .operational import contract
    import shutil
    assert not REG.exists();inputs={}
    for ds in ('openalex','monet'):
        p=parent.directory(ds)/'contrasts.json';r=read(p);assert r['scientific_status']=='complete';inputs[ds]={}
        for frame in parent.FRAMES:
            for policy in parent.POLICIES:
                inputs[ds][frame+'_'+policy]=dict(before=r['inputs'][frame+'_owner'],after=r['inputs'][frame+'_'+policy])
    paths=list(dict.fromkeys([__file__,*[v['path'] for v in read(parent.REG)['sources']]]));jobs=[dict(id='44-overlap-gain-loss-qualify',args=['qualify'],seconds=120,threads=2,memory=2,disk=.002,gpu=False,outputs=[str(QUAL)])]
    for ds in inputs:jobs.append(dict(id='44-overlap-gain-loss-'+ds,args=['run',ds],seconds=180,threads=2,memory=4,disk=.004,gpu=False,outputs=[str(directory(ds)/'complete.json')]))
    with admission_lock(ROOT):
        forecast=capacity_dimension.forecast(jobs);actual=campaign_disk_used(ROOT)/GIB;pending=[]
        for p in (ROOT/'queue').glob('*.json'):
            j=read(checked(read(p)['spec']))
            if not (ROOT/'jobs'/j['id']/'receipt.json').exists():pending.append(j)
        peak=actual+sum(j['disk_gib'] for j in pending)+sum(j['disk'] for j in jobs)+.02+.2
        assert peak<6 and shutil.disk_usage('/data').free/GIB-(peak-actual)>=60
        assert shutil.disk_usage('/data2').free/GIB>=60 and shutil.disk_usage('/').free/GIB>=20
        serial=sum(j['seconds']+20 for j in [*pending,*jobs]);assert datetime.now(timezone.utc).timestamp()+serial<datetime.fromisoformat(contract()['new_work_cutoff_utc']).timestamp()
        immutable(REG,dict(status='registered',experiment_id=EXPERIMENT,created_utc=now(),campaign=bind(ROOT/'operational-contract-v2.json'),parent=bind(parent.REG),sources=[bind(p) for p in paths],inputs=inputs,
            motivation='H15visible source mass rises sharply whileB15/B250/B2000recall barely changes. Existing outcomes do not distinguish unrecovered newtargets from exactly offsetting gains/losses.',
            hypothesis='Newlyvisible targetmass mostly remains beyond inspectedmapranks; competingoldtargetloss is not the principal explanation for flatnetrecovery. This is an adaptive exploratory continuation,notconfirmation.',
            roles='Same4096exposed H15developmentfamilies,262144references,allfourframe/visibilitycells andbothdatasets. Stored exactrank arrays only; no additional query,fit,sourcegraph,sourcevectors,embedding or dataset.',
            analysis='Exact fractional-tie decomposition at allsix originalbudgets: newlyvisible targetgain minus loss onpreviouslyvisible targets equalsnetrecall change. Preservefullmass/identity/old-rankmonotonicity. Conditional2000familyintervals onper-queryterms; descriptive source-mass-weighted lower/upper rankquantiles fornewtargets.',
            gates='No newpromotion oruseful-effect gate. OriginalH15margins unchanged; source-mass rankquantiles are descriptive. Distant ranks do not bythemselves identify thecauseofgeometry.',
            stopping='One algebraqualification and one180-second analysisperdataset; any identity/decomposition failure invalidatesthatanalysis. No reranking,additionaldata,parametersearch or automaticcontinuation.',
            forecast=dict(**forecast,new_storage_gib_bound=.03,actual_storage_gib=actual,prospective_storage_with_all_reservations_and_closeout_gib=peak,all_older_and_new_stages_serial_seconds=serial),stages=jobs))
        for d in jobs:
            j=spec(d['id'],MODULE+'.overlap_gain_loss',d['args'],threads=2,memory=d['memory'],seconds=d['seconds'],disk=d['disk'],outputs=d['outputs'],card='U7',experiment=EXPERIMENT,registration=REG,sources=paths,category='diagnostic');j['research_phase']='larger_followup'
            deps=[dict(path=str(ENROLLED),status='complete')]
            if d['args'][0]=='run':deps.append(dict(path=str(QUAL),status='passed'))
            enqueue(j,deps)
        immutable(ENROLLED,dict(status='complete',registration=bind(REG),jobs=[j['id'] for j in jobs],forecast=forecast,created_utc=now()))
    print(json.dumps(read(REG)['forecast'],indent=2))


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
