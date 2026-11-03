"""Secondary owner-cluster sensitivity; no new scores or advancement gates."""
from .common import *
from . import global_structure_core as statistics
from . import bulk_window_inputs as inputs
from .stage_benchmarks import job
from .queue_phase_v11 import injected
from .scheduler_phase_v3 import validate as validate_job
import numpy as np
import sys
import time

INTENT=ROOT/'registrations/routing-owner-sensitivity-intent-v1.json'
REG=ROOT/'registrations/routing-owner-sensitivity-v1.json'
QUAL=ROOT/'reports/routing-owner-sensitivity-qualification-v1.json'
BASE=ROOT/'reports/routing-owner-sensitivity'
SEED=20261024
DRAWS=2000
METRICS=['B15','B250','B2000','FFR0.01pct','FFR0.1pct','FFR1pct','source_coverage','loaded_references','hierarchy_requests']


def paths(family,support,count):
    support,count=int(support),int(count);intent=read(INTENT)
    f=next(v for v in intent['families'] if v['name']==family)
    assert dict(support=support,count=count) in f['cases']
    key=f'support{support}m-ref{count//1000000}m';folder=ROOT/'reports'/family/key
    return dict(family=family,support=support,count=count,key=key,protocol=f,
        gate=folder/'gate.json',routes=folder/'routes.json',scores=folder/'scores.json',
        output=BASE/family/key/'summary.json',registration=ROOT/'registrations/routing-owner-sensitivity'/family/(key+'.json'))


def comparisons(protocol):
    pairs=[]
    for arm in protocol['arms']:
        controls=list(protocol['controls'])
        if arm in ['anchor_quadrant025','anchor_quadrant050']:controls.append('anchor_owner'+arm[-3:])
        pairs.extend((control,arm) for control in controls)
    return pairs


def describe(values,owners,groups):
    values=np.asarray(values,np.float64);owners=np.asarray(owners);groups=np.asarray(groups)
    assert values.ndim==2 and len(values)==len(owners)==len(groups) and np.isfinite(values).all()
    labels,reverse,counts=np.unique(owners,return_inverse=True,return_counts=True)
    assert len(labels)>=2 and counts.max()<len(values)
    family=statistics.family_summary(values,groups,SEED,DRAWS)
    owner=statistics.family_summary(values,owners,SEED,DRAWS)
    np.testing.assert_allclose(family['mean'],owner['mean'],rtol=0,atol=2e-12)
    sums=np.zeros((len(labels),values.shape[1]));np.add.at(sums,reverse,values)
    leave=(sums.sum(0)-sums)/(len(values)-counts[:,None])
    mean=np.asarray(owner['mean']);shift=leave-mean
    argmax=np.argmax(np.abs(shift),axis=0)
    return dict(query_family=family,original_owner=dict(owner,cluster_unit='original query owner'),
        leave_owner_out_minimum=leave.min(0).tolist(),leave_owner_out_maximum=leave.max(0).tolist(),
        maximum_absolute_leave_owner_out_shift=np.abs(shift).max(0).tolist(),
        greatest_influence_owner=labels[argmax].astype(int).tolist(),
        leave_owner_out_means=leave,owner_labels=labels,owner_query_counts=counts)


def context(c):
    f=c['protocol'];assert bind(f['master']['path'])==f['master']
    gate=read(c['gate']);routes=read(c['routes']);scores=read(c['scores'])
    assert gate['master']==routes['master']==f['master']
    assert gate['scores']==bind(c['scores']) and gate['routes']==scores['routes']==bind(c['routes'])
    assert set(scores['scores'])==set(routes['arms'])==set(f['arms'])
    b=routes['inputs'];owners=inputs.array(b['owner'])[c['count']:]
    ids=inputs.array(b['ids'])[c['count']:]
    assert owners.shape==ids.shape==(4096,) and ((owners>=0)&(owners<512)).all()
    assert len(np.unique(ids))==4096
    groups_binding=read(ROOT/'registrations/public-dev-metadata-v1.json')['datasets']['openalex-denseon']['groups']
    groups=inputs.array(groups_binding);assert groups.shape==owners.shape
    values={};bindings=[bind(c[k]) for k in ['gate','routes','scores']]+[b['owner'],b['ids'],groups_binding]
    identity=None
    for arm,record in scores['scores'].items():
        assert bind(record['path'])==record;score=read(record['path']);bindings.append(record)
        current={k:score['identity'][k] for k in ['fit','query_ids_sha256','reference_ids_set_sha256','truth']}
        if identity is None:identity=current
        else:assert current==identity
        a={k:inputs.array(score['arrays'][k]) for k in ['recall','coverage','eligible_reference_count']}
        requests=inputs.array(routes['arms'][arm]['request_count'])
        values[arm]=np.c_[a['recall'],a['coverage'],a['eligible_reference_count'],requests]
        assert values[arm].shape==(4096,9) and np.isfinite(values[arm]).all()
        np.testing.assert_allclose(a['recall'].mean(0),score['means'],rtol=0,atol=2e-14)
    return dict(values=values,owners=owners,groups=groups,gate=gate,bindings=bindings)


def validate():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(__file__)
    assert q['intent']==bind(INTENT) and q['statistics']==bind(statistics.__file__)
    assert read(INTENT)['metrics']==METRICS
    if REG.exists():
        r=read(REG);assert r['source']==bind(__file__) and r['qualification']==bind(QUAL)


def run(family,support,count):
    from threadpoolctl import threadpool_limits
    threadpool_limits(1);validate();start=time.monotonic();cpu=time.process_time()
    c=paths(family,support,count);r=read(c['registration']);x=context(c)
    assert r['inputs']==x['bindings'] and r['registration']==bind(REG)
    records=[];arrays={};labels,counts=np.unique(x['owners'],return_counts=True)
    for control,candidate in comparisons(c['protocol']):
        delta=x['values'][candidate]-x['values'][control]
        s=describe(delta,x['owners'],x['groups']);key=candidate+'__minus__'+control
        arrays[key]=s.pop('leave_owner_out_means');s.pop('owner_labels');s.pop('owner_query_counts')
        row=next(v for v in x['gate']['records'] if v['arm']==candidate)
        if family=='local-neighbor-routing':
            old=row['paired_recall_difference_to_bulk12' if control=='bulk12_replay' else 'paired_recall_difference_to_boundary025']
        else:old=row['paired_recall_differences'][control]
        for field in ['mean','ci95']:
            np.testing.assert_allclose(np.asarray(s['query_family'][field])[..., :6],old[field],rtol=0,atol=2e-14)
        records.append(dict(control=control,candidate=candidate,**s,original_query_family_recall_intervals_replayed=True))
    family_labels=np.unique(x['groups'])
    crossings=np.array([len(np.unique(x['owners'][x['groups']==g])) for g in family_labels])
    folder=c['output'].parent;folder.mkdir(parents=True,exist_ok=True);path=folder/'leave-owner-out.npz';assert not path.exists()
    np.savez(path,owner_labels=labels,owner_query_counts=counts,**arrays)
    immutable(c['output'],dict(status='complete',registration=bind(c['registration']),protocol=bind(REG),
        family=family,key=c['key'],source_support_rows=c['support']*1000000,reference_count=c['count'],
        metric_order=METRICS,records=records,arrays=bind(path),inputs=x['bindings'],
        query_count=len(x['owners']),observed_owners=len(labels),owner_query_count_quantiles=np.quantile(counts,[0,.5,.95,1]).tolist(),
        public_query_families=len(family_labels),families_crossing_owners=int((crossings>1).sum()),
        maximum_owners_per_family=int(crossings.max()),all_original_query_family_intervals_replayed=True,
        no_primary_score_gate_or_transfer_change=True,interpretation=read(INTENT)['uncertainty'],
        source=bind(__file__),statistics=bind(statistics.__file__),
        cpu_seconds=time.process_time()-cpu,elapsed_seconds=time.monotonic()-start,completed_utc=now()))
    print('Routing owner sensitivity',family,c['key'],len(records),'comparisons',flush=True)


def stage_cell(family,support,count):
    validate();c=paths(family,support,count)
    if c['registration'].exists():return
    x=context(c)
    immutable(c['registration'],dict(status='registered',registration=bind(REG),inputs=x['bindings'],source=bind(__file__),registered_utc=now()))
    job('routing-owner-sensitivity-'+family+'-'+c['key'],
        [PYTHON,'-m',MODULE+'.routing_owner_sensitivity','run',family,support,count],
        seconds=300,threads=1,memory=3,disk=.01,outputs=[c['output']],
        dependencies=[REG,QUAL,c['registration'],c['gate'],c['routes'],c['scores']],priority=94)


def stage():
    validate()
    immutable(REG,dict(status='registered',source=bind(__file__),qualification=bind(QUAL),intent=bind(INTENT),
        primary_scores_gates_or_transfers_changed=False,registered_utc=read(QUAL)['completed_utc']))
    count=0
    for family in read(INTENT)['families']:
        for cell in family['cases']:
            c=paths(family['name'],cell['support'],cell['count'])
            if c['gate'].exists():stage_cell(family['name'],cell['support'],cell['count']);count+=1
    print('Owner sensitivity available cells staged',count,flush=True)


def qualify():
    # Literal repeated rows independently check the inherited cluster statistic.
    fixtures=[];rng=np.random.default_rng(221025)
    for sizes in [[2,2,2,2],[1,3,5,11],[1,1,1,25]]:
        owner=np.repeat(np.arange(len(sizes))*5+3,sizes);groups=np.arange(len(owner))//2
        values=rng.integers(-16,17,(len(owner),9))/32
        s=describe(values,owner,groups);labels=np.unique(owner);samples=[];rr=np.random.default_rng(SEED)
        for _ in range(DRAWS):
            chosen=rr.integers(0,len(labels),len(labels));rows=np.concatenate([np.flatnonzero(owner==labels[g]) for g in chosen])
            samples.append(values[rows].mean(0))
        np.testing.assert_allclose(s['original_owner']['ci95'],np.quantile(samples,[.025,.975],axis=0),rtol=0,atol=2e-15)
        expected=np.array([values[owner!=g].mean(0) for g in labels])
        np.testing.assert_allclose(s['leave_owner_out_means'],expected,rtol=0,atol=2e-15)
        fixtures.append(dict(owner_sizes=sizes,literal_resamples=DRAWS,leave_owner_out_oracle=True))
    for values,owner in [(np.full((4,9),np.nan),np.arange(4)),(np.ones((4,9)),np.zeros(4))]:
        try:describe(values,owner,np.arange(4))
        except AssertionError:pass
        else:raise AssertionError('Invalid sensitivity input accepted')
    captured=[];stored={}
    def capture(identifier,argv,**kwargs):
        spec=dict(id=identifier,argv=list(map(str,argv)),gpu=False,is_fit=False,seconds=kwargs['seconds'],threads=kwargs['threads'],
            memory_gib=kwargs['memory'],disk_gib=kwargs['disk'],expected_outputs=list(map(str,kwargs['outputs'])),env={})
        validate_job(spec,read(ROOT/'campaign.json'));captured.append(spec)
    def fake_bind(path):return dict(path=str(path),sha256='fixture')
    stage=injected(stage_cell,validate=lambda:None,context=lambda c:dict(bindings=[]),
        immutable=lambda p,v:stored.setdefault(str(p),v),bind=fake_bind,job=capture)
    for f in read(INTENT)['families']:
        for c in f['cases']:stage(f['name'],c['support'],c['count'])
    assert len(captured)==12 and len({s['id'] for s in captured})==12 and len(stored)==12
    witnesses=[]
    for f in read(INTENT)['families']:
        for cc in f['cases']:
            c=paths(f['name'],cc['support'],cc['count'])
            if c['gate'].exists():
                x=context(c);witnesses.append(dict(family=f['name'],key=c['key'],observed_owners=len(np.unique(x['owners'])),bindings=x['bindings']))
    immutable(QUAL,dict(status='passed',source=bind(__file__),intent=bind(INTENT),statistics=bind(statistics.__file__),
        independent_literal_cluster_fixtures=fixtures,invalid_fixtures_rejected=2,
        submitted_virtual_jobs=len(captured),all_available_input_identities_checked=witnesses,
        no_real_queue_written=True,no_new_owner_intervals_on_actual_scores_computed=True,completed_utc=now()))
    print('Owner sensitivity qualified: 6000 literal resamples and 12 virtual jobs.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
