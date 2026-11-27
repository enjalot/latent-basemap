"""Frozen primary-query insertion on the native, density and conditional maps."""
from .common import *
from .jobs import enqueue,spec
from . import fresh_primary,fresh_source_lookup,replication_queries as parent
from . import insertion_pipeline as core
import inspect
import types
import numpy as np
import sys
import time

REG=ROOT/'registrations/fresh-primary-placement-v1.json'
QUAL=ROOT/'reports/insertion-pipeline-twelve-witnesses-v1.json'
CONTEXT=ROOT/'data/fresh-primary-insertion-context/receipt.json'


def load(b):return np.load(checked(b),mmap_mode='r')


def register():
    primary=read(fresh_primary.REG)
    cases=[dict(name='native',fit=primary['references']['native_fit']),
           dict(name='density',fit=primary['references']['density_fit'])]
    for seed in [43,44]:
        name=f'actual4m4m-initnoise001-s{seed}'
        cases.append(dict(name=f'conditional_s{seed}',fit_path=str(ROOT/'fits'/name/'fit.json'),
            fit_registration=bind(ROOT/'registrations'/(name+'.json'))))
    immutable(REG,dict(status='registered',source=bind(__file__),primary_contract=bind(fresh_primary.REG),
        cases=cases,source_inputs_registration=bind(fresh_source_lookup.REG),
        source_inputs_path=str(fresh_source_lookup.OUT),insertion_sources=parent.sources(),
        numerical_qualification=bind(parent.QUAL),
        inherited_stage_functions={k:hashlib.sha256(inspect.getsource(getattr(parent,k)).encode()).hexdigest() for k in ['fermi','search']},
        adaptation='Reuse the exact fermi/search Python function code objects with only context and registration globals rebound. Supply a separately identified fresh-query owner/ID context; never represent fresh queries as the historical development role. prepare_arrays and micro are unchanged.',
        qualification_clarification='The original qualification enumerated11 distinct rows although its prose said12. Add query2047 and retain both receipts; the combined record must enumerate12 distinct development queries.',
        outputs='Compute all inherited stages for audit. Primary evaluation uses native four_start, native/density halving, and conditional halving exactly as the already frozen primary contract declares.',
        truth_policy='Read no global evaluation truth. All method placements and routes must be frozen before scored comparisons are reviewed.',registered_utc=now()))
    enqueue(spec('insertion-pipeline-twelve-witnesses-v1',MODULE+'.fresh_placement',['qualify'],
        threads=4,memory=8,seconds=300,disk=.01,outputs=[QUAL]),dependencies=[{**bind(REG),'status':'registered'}])
    enqueue(spec('fresh-primary-insertion-context-v1',MODULE+'.fresh_placement',['query_context'],
        threads=1,memory=2,seconds=300,disk=.1,outputs=[CONTEXT]),
        dependencies=[dict(path=str(fresh_source_lookup.OUT),status='complete'),dict(path=str(QUAL),status='passed')])
    for c in cases:
        name=c['name'];folder=ROOT/'placements/fresh-primary'/name;fp=c.get('fit',{}).get('path',c.get('fit_path'))
        for action,threads,memory,seconds,gpu,output,deps in [
            ('prepare',4,10,1800,False,folder/'preparation.json',[dict(path=str(CONTEXT),status='complete'),dict(path=fp,status='complete')]),
            ('fermi',4,10,600,True,folder/'fermi.json',[dict(path=str(folder/'preparation.json'),status='complete')]),
            ('search',4,8,1800,False,folder/'search.json',[dict(path=str(folder/'fermi.json'),status='complete')])]:
            enqueue(spec('fresh-placement-'+name+'-'+action,MODULE+'.fresh_placement',[action,name],
                threads=threads,memory=memory,seconds=seconds,gpu=gpu,disk=.1,outputs=[output]),
                dependencies=[{**bind(REG),'status':'registered'},*deps])
    print('Fresh primary placement chain registered',flush=True)


def validate():
    reg=read(REG)
    assert reg['source']==bind(__file__) and reg['insertion_sources']==parent.sources()
    checked(reg['primary_contract']);checked(reg['source_inputs_registration']);checked(reg['numerical_qualification'])
    return reg


def qualify():
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);reg=validate();old=read(parent.QUAL);assert old['status']=='passed'
    start=time.monotonic();original=parent.validate();fit=read(checked(original['native_fit']))
    p=read(checked(fit['partition']));world=load(fit['coordinates']);anchors=load(fit['query_source15'])
    n=fit['reference_count'];owner=load(p['owner']);ids=load(p['ids']);row=2047;rows=np.array([row])
    assert row not in old['rows'] and len(old['rows'])==11
    prep=read(checked(original['native_preparation']));a={k:load(b) for k,b in prep['arrays'].items()}
    actual=core.prepare_arrays(world,owner[:n],owner[n:][rows],ids[n:][rows],anchors[rows],p,a['gram'][rows])
    for k,v in actual.items():np.testing.assert_array_equal(v,a[k][rows])
    previous={k:load(read(checked(b))['coordinates']) for k,b in original['native_placements'].items()}
    np.testing.assert_array_equal(core.micro(a,world,anchors,rows),previous['micro'][rows])
    points=np.asarray(world[np.flatnonzero(owner[:n]==owner[n+row])])
    value=core.search_one(points,np.asarray(world[anchors[row]]),previous['micro'][row],previous['fermi'][row],
        a['scale'][row],a['lower'][row],a['upper'][row],full_witness=True)
    for k,v in value['coordinates'].items():np.testing.assert_array_equal(v,previous[k][row])
    immutable(QUAL,dict(status='passed',registration=bind(REG),original=bind(parent.QUAL),
        added_row=row,rows=sorted([*old['rows'],row]),all_preparation_and_CPU_stages_replayed=True,
        qualification_prose_discrepancy='Original source chose11 distinct queries; this separately bound supplement makes12. Original artifact and registration are retained unchanged.',
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def query_context():
    reg=validate();primary=read(checked(reg['primary_contract']));inputs=read(fresh_source_lookup.OUT)
    assert inputs['status']=='complete' and inputs['registration']==reg['source_inputs_registration']
    assert inputs['primary_contract']==reg['primary_contract'] and not inputs['reserve_opened']
    p=read(checked(primary['references']['partition']));n=primary['references']['count']
    qo=load(inputs['arrays']['query_owner']);qi=load(primary['queries']['arrays']['stable_ids'])
    owner=load(p['owner']);ids=load(p['ids']);assert len(qi)==len(qo)==4096
    assert not np.intersect1d(qi,ids[:n]).size
    folder=CONTEXT.parent
    arrays=parent.save(folder,dict(owner=np.r_[owner[:n],qo],ids=np.r_[ids[:n],qi]))
    value=dict(status='complete',registration=bind(REG),source_inputs=bind(fresh_source_lookup.OUT),
        primary_contract=reg['primary_contract'],source_reference_partition=primary['references']['partition'],
        reference_count=n,query_count=len(qi),query_role='fresh_primary',
        owner=arrays['owner'],ids=arrays['ids'],lower=p['lower'],upper=p['upper'],geometry=p['geometry'],
        scope='Only query identities and training-anchor-voted owners are new. Reference IDs, reference owners and frozen rectangles retain their original order.',
        evaluation_truth_opened=False,reserve_opened=False,completed_utc=now())
    immutable(CONTEXT,value)


def context(name):
    reg=validate();c=next(v for v in reg['cases'] if v['name']==name)
    fp=checked(c['fit']) if 'fit' in c else Path(c['fit_path']);fit=read(fp)
    assert fit['status']=='complete'
    if 'fit_registration' in c:assert fit['registration']==c['fit_registration']
    p=read(CONTEXT);assert p['status']=='complete' and p['registration']==bind(REG)
    assert p['source_reference_partition']==fit['partition']
    inputs=read(checked(p['source_inputs']));anchors=load(inputs['arrays']['reference_anchors'])
    return reg,c,fp,fit,p,load(fit['coordinates']),anchors,ROOT/'placements/fresh-primary'/name


def prepare(name):
    start=time.monotonic();reg,c,fp,fit,p,world,anchors,folder=context(name)
    assert read(QUAL)['status']=='passed'
    inputs=read(checked(p['source_inputs']));gram=load(inputs['arrays']['reference_gram_packed'])
    owner=load(p['owner']);ids=load(p['ids']);n=fit['reference_count']
    a=core.prepare_arrays(world,owner[:n],owner[n:],ids[n:],anchors,p,gram)
    value=core.micro(a,world,anchors,np.arange(len(anchors)))
    for rows in [np.array([4095,2048,0]),np.array([0])]:
        np.testing.assert_array_equal(core.micro(a,world,anchors,rows),value[rows])
    records=parent.save(folder/'preparation',a)
    micro=parent.save(folder/'micro',dict(coordinates=value))['coordinates']
    immutable(folder/'preparation.json',dict(status='complete',registration=bind(REG),qualification=bind(QUAL),
        fit=bind(fp),query_context=bind(CONTEXT),arrays=records,micro=micro,
        query_source15=inputs['arrays']['reference_anchors'],source_gram=inputs['arrays']['reference_gram_packed'],
        query_role='fresh_primary',evaluation_truth_opened=False,reserve_opened=False,
        elapsed_seconds=time.monotonic()-start,completed_utc=now()))


def inherited(action,name):
    reg=validate();function=getattr(parent,action)
    assert hashlib.sha256(inspect.getsource(function).encode()).hexdigest()==reg['inherited_stage_functions'][action]
    # The numerical function body and all its helpers remain untouched.
    namespace=dict(function.__globals__,context=context,REG=REG)
    return types.FunctionType(function.__code__,namespace,function.__name__,function.__defaults__,function.__closure__)(name)


def fermi(name):return inherited('fermi',name)
def search(name):return inherited('search',name)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
