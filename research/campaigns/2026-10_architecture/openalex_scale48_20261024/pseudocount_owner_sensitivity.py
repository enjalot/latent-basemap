"""Extend the frozen owner-sensitivity statistic to R46 without gate changes."""
from .common import *
from . import routing_owner_sensitivity as parent
from . import anchor_pseudocount_routing as experiment
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import numpy as np
import sys

INTENT=ROOT/'registrations/pseudocount-owner-sensitivity-intent-v1.json'
REG=ROOT/'registrations/pseudocount-owner-sensitivity-v1.json'
QUAL=ROOT/'reports/pseudocount-owner-sensitivity-qualification-v1.json'
BASE=parent.BASE
METRICS=parent.METRICS


def paths(family,support,count):
    return injected(parent.paths,INTENT=INTENT,BASE=BASE)(family,support,count)


def comparisons(protocol):
    pairs=[]
    for arm in protocol['arms']:
        controls=list(protocol['controls'])
        if arm=='posterior_tau2':controls.append('mean_weight_tau2')
        pairs.extend((control,arm) for control in controls)
    return pairs


def validate():
    parent.validate();experiment.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(__file__) and q['intent']==bind(INTENT)
    assert q['parent_source']==bind(parent.__file__) and q['statistics']==bind(parent.statistics.__file__)
    assert read(INTENT)['metrics']==METRICS
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)


def routine():
    return injected(parent.run,validate=validate,paths=paths,comparisons=comparisons,
        INTENT=INTENT,REG=REG,QUAL=QUAL,BASE=BASE,__file__=__file__)


def run(family,support,count):
    f=routine();assert f.__code__ is parent.run.__code__
    return f(family,support,count)


def stage_cell(family,support,count):
    validate();c=paths(family,support,count)
    if c['registration'].exists():return
    x=parent.context(c)
    immutable(c['registration'],dict(status='registered',registration=bind(REG),inputs=x['bindings'],source=bind(__file__),registered_utc=now()))
    job('pseudocount-owner-sensitivity-'+c['key'],[PYTHON,'-m',MODULE+'.pseudocount_owner_sensitivity','run',family,support,count],
        seconds=300,threads=1,memory=3,disk=.01,outputs=[c['output']],
        dependencies=[REG,QUAL,c['registration'],c['gate'],c['routes'],c['scores']],priority=94)


def stage():
    validate()
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),
        parent_source=bind(parent.__file__),primary_scores_gates_or_transfers_changed=False,registered_utc=read(QUAL)['completed_utc']))
    count=0
    for f in read(INTENT)['families']:
        for cell in f['cases']:
            c=paths(f['name'],cell['support'],cell['count'])
            if c['gate'].exists():stage_cell(f['name'],cell['support'],cell['count']);count+=1
    print('Pseudo-count owner sensitivity cells staged',count,flush=True)


def qualify():
    parent.validate();experiment.validate()
    assert routine().__code__ is parent.run.__code__
    assert routine().__globals__['describe'] is parent.describe
    assert routine().__globals__['context'] is parent.context
    intent=read(INTENT);assert intent['parent_qualification']==bind(parent.QUAL)
    f=intent['families'][0];assert f['arms']==experiment.ARMS and f['master']==bind(experiment.MASTER)
    assert len(comparisons(f))==25
    values=np.random.default_rng(42025).integers(-20,21,(19,9))/32
    owners=np.repeat([2,7,11],[1,5,13]);groups=np.arange(19)
    s=parent.describe(values,owners,groups);rng=np.random.default_rng(parent.SEED);samples=[]
    for _ in range(parent.DRAWS):
        labels=rng.choice([2,7,11],3,replace=True)
        rows=np.concatenate([np.flatnonzero(owners==label) for label in labels])
        samples.append(values[rows].mean(0))
    np.testing.assert_allclose(s['original_owner']['ci95'],np.quantile(samples,[.025,.975],axis=0),rtol=0,atol=2e-15)
    np.testing.assert_allclose(s['leave_owner_out_means'],[values[owners!=k].mean(0) for k in [2,7,11]],rtol=0,atol=2e-15)
    captured=[];stored={}
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));captured.append(spec)
    def fixture_paths(family,support,count):
        c=paths(family,support,count)
        return dict(c,registration=ROOT/'qualification-virtual-pseudocount-owner'/(c['key']+'.json'))
    fn=injected(stage_cell,validate=lambda:None,paths=fixture_paths,parent=type('Fixture',(),{'context':staticmethod(lambda c:dict(bindings=[]))}),
        immutable=lambda p,v:stored.setdefault(str(p),v),bind=lambda p:dict(path=str(p),sha256='fixture'),job=capture)
    for cell in f['cases']:fn(f['name'],cell['support'],cell['count'])
    assert len(captured)==len(stored)==4 and len({s['id'] for s in captured})==4
    witnesses=[]
    for cell in f['cases']:
        c=paths(f['name'],cell['support'],cell['count'])
        if c['gate'].exists():
            x=parent.context(c)
            for control,candidate in comparisons(f):
                row=next(v for v in x['gate']['records'] if v['arm']==candidate)
                assert control in row['paired_recall_differences']
            witnesses.append(dict(key=c['key'],inputs=x['bindings']))
    immutable(QUAL,dict(status='passed',source=bind(__file__),intent=bind(INTENT),parent_source=bind(parent.__file__),
        statistics=bind(parent.statistics.__file__),parent_qualification=bind(parent.QUAL),
        unchanged_numeric_run_code=True,unchanged_context_and_statistic_functions=True,literal_resamples=parent.DRAWS,
        all_leave_owner_out_oracles_passed=True,submitted_virtual_jobs=4,available_inputs=witnesses,
        no_actual_owner_intervals_computed=True,no_real_queue_written=True,completed_utc=now()))
    print('Pseudo-count owner sensitivity qualified with unchanged numerical functions.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
