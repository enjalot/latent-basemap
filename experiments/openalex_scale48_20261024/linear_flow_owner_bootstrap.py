"""Extend the unchanged density whole-owner sensitivity to all R32 transfers."""
from .common import *
from . import density_owner_bootstrap as original
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
from .stage_benchmarks import job
import numpy as np
import sys

INTENT=ROOT/'registrations/linear-flow-density-owner-bootstrap-intent-v1.json'
REG=ROOT/'registrations/linear-flow-density-owner-bootstrap-v1.json'
QUAL=ROOT/'reports/linear-flow-density-owner-bootstrap-qualification-v1.json'
BASE=ROOT/'reports/linear-flow-density-owner-bootstrap'


def validate():
    original.validate();q=read(QUAL)
    assert q['status']=='passed' and q['source']==bind(__file__) and q['intent']==bind(INTENT)
    for b in q['bound_sources']:assert bind(b['path'])==b
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)


def routine():
    return injected(original.run,REG=REG,INTENT=INTENT,BASE=BASE,validate=validate)


def run(index):
    f=routine();assert f.__code__ is original.run.__code__;f(index)


def stage():
    validate();q=read(QUAL)
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),
        original_registration=bind(original.REG),original_numerical_code_unchanged=True,new_scores_gates_or_selection=False,registered_utc=now()))
    for index,c in enumerate(read(INTENT)['cases']):
        witness=q['actual_point_estimate_witnesses'][index];assert witness['key']==c['key']
        job('linear-flow-density-owner-bootstrap-'+c['key'],[PYTHON,'-m',MODULE+'.linear_flow_owner_bootstrap','run',index],
            seconds=600,threads=1,memory=3,disk=.01,outputs=[BASE/c['key']/'summary.json'],
            dependencies=[REG,QUAL,INTENT,*[m['density']['path'] for m in c['models'].values()],*[v['path'] for v in witness['decompositions']]],priority=94)
    print('Three bounded linear-flow whole-owner audits staged; all12 transfer contrasts retained.',flush=True)


def qualify():
    original.validate();intent=read(INTENT);parent=read(original.INTENT)
    assert intent['bootstrap']==parent['bootstrap'] and len(intent['cases'])==3
    assert sum(len(c['comparisons']) for c in intent['cases'])==12
    witnesses=[]
    for c in intent['cases']:
        x=original.context(c)
        values=original.core.correlations(original.core.RankIndex(x['source']),
            [original.core.RankIndex(v) for v in x['map_radii']],np.ones(len(x['source']),np.int64))
        for j,name in enumerate(x['names']):
            np.testing.assert_allclose(values[j],read(c['models'][name]['density']['path'])['density']['0.001']['spearman'],rtol=0,atol=2e-14)
        witnesses.append(dict(key=c['key'],models=x['names'],anchors=len(x['source']),owners=len(np.unique(x['owners'])),
            decompositions=x['inherited_decompositions'],original_density_estimates_replayed=True,common_source_mask_and_owners=True))
    f=routine();assert f.__code__ is original.run.__code__
    for key,value in original.run.__globals__.items():
        if key not in ['REG','INTENT','BASE','validate']:assert f.__globals__[key] is value
    jobs=[];writes=[]
    fakeq=dict(actual_point_estimate_witnesses=witnesses)
    def fake_read(path):return fakeq if Path(path)==QUAL else read(path)
    def fake_bind(path):return dict(path=str(path),sha256='fixture') if Path(path)==QUAL else bind(path)
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));assert len(kwargs['dependencies'])==13;jobs.append(spec)
    injected(stage,validate=lambda:None,read=fake_read,bind=fake_bind,immutable=lambda p,v:writes.append((p,v)),job=capture)()
    assert len(jobs)==3 and len(writes)==1 and all(j['seconds']==600 and j['threads']==1 and j['memory_gib']==3 for j in jobs)
    immutable(QUAL,dict(status='passed',source=bind(__file__),intent=bind(INTENT),
        bound_sources=[bind(original.__file__),bind(original.core.__file__),bind(original.QUAL),bind(original.inherited.__file__)],
        actual_point_estimate_witnesses=witnesses,original_numerical_function_and_nonadapter_globals_unchanged=True,
        original_density_point_estimates_replayed=15,virtual_jobs=3,original_bootstrap_parameters_unchanged=True,
        no_new_actual_cluster_outcomes_opened=True,no_queue_written=True,completed_utc=now()))
    print('Linear-flow owner sensitivity qualified:15exact point estimates and3bounded virtual jobs.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
