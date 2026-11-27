"""Preserve metric work while bounding scheduler-only job labels to 120 bytes."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import re
import sys


REG=ROOT/'registrations/bounded-metric-job-ids-v1.json'
QUAL=ROOT/'reports/bounded-metric-job-ids-qualification-v1.json'


def compact(identifier):
    assert re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]*',identifier)
    return identifier if len(identifier)<=120 else 'alias-'+identifier[:84]+'-'+hashlib.sha256(identifier.encode()).hexdigest()[:20]


def qualify():
    original=['a','x'*120,'x'*121,'x'*300,'x'*299+'y','y'*1000]
    mapped=[compact(x) for x in original]
    assert len(set(mapped))==len(original)
    assert mapped[:2]==original[:2] and all(re.fullmatch(r'[a-zA-Z0-9][a-zA-Z0-9_.-]{0,119}',x) for x in mapped)
    assert all(compact(x)==x for x in mapped)
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),boundary_lengths=[len(x) for x in original],
        unchanged_legal_labels=True,deterministic_unique_fixture_aliases=True,idempotent=True,
        only_spec_id_can_change=True,completed_utc=now()))


def sweep():
    q=read(QUAL);r=read(REG);assert q['status']=='passed' and q['source']==r['source']==bind(Path(__file__))
    assert r['qualification']==bind(QUAL)
    entries=[(p,read(p)) for p in (ROOT/'queue').glob('*.json')];changes=[]
    for p,e in entries:
        old=e['id']
        if len(old)<=120 or (ROOT/'queue-cancelled'/p.name).exists() or (ROOT/'jobs'/old/'receipt.json').exists():continue
        assert e['job']==bind(e['job']['path']);s=read(e['job']['path']);assert not s['is_fit']
        assert not (ROOT/'jobs'/old/'state.json').exists(), 'Started work is outside this label-only repair'
        old_receipt=str(ROOT/'jobs'/old/'receipt.json')
        assert not any(old_receipt in item['dependencies'] for _,item in entries)
        new=compact(old);expected=dict(s,id=new);validate(expected,read(ROOT/'campaign.json'))
        record=ROOT/'reports/bounded-metric-job-ids'/(hashlib.sha256(old.encode()).hexdigest()+'.json')
        immutable(record,dict(status='admitted',registration=bind(REG),original_queue=bind(p),original_spec=e['job'],
            successor=new,only_changed_spec_field='id',argv_resources_outputs_and_dependencies_unchanged=True,
            no_started_or_completed_numerical_attempt=True,admitted_utc=now()))
        immutable(ROOT/'queue-cancelled'/p.name,dict(successor=new,reason='Scheduler label exceeds the 120-character contract; retain original and alias only the label.',
            admission=bind(record),cancelled_utc=now()))
        job(new,s['argv'],gpu=s['gpu'],fit=s['is_fit'],seconds=s['seconds'],threads=s['threads'],
            memory=s['memory_gib'],disk=s['disk_gib'],outputs=s['expected_outputs'],dependencies=e['dependencies'],
            priority=e['priority'],env=s.get('env'))
        assert read(ROOT/'specs'/(new+'.job.json'))==expected
        changes.append(dict(original=old,successor=new,admission=bind(record)))
    print('Bounded metric job labels:',len(changes),'unstarted labels aliased; numerical commands unchanged.',flush=True)


def stage():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    immutable(REG,dict(status='registered',source=bind(Path(__file__)),qualification=bind(QUAL),
        policy='For an unstarted non-fit metric job whose otherwise legal scheduler label exceeds 120 characters, keep the original queue/spec and cancellation record, then enqueue a deterministic bounded label. Only spec.id changes. Arguments, resources, outputs, prerequisite paths and priority stay exact. Refuse jobs with receipt-based dependents or existing execution state.',
        scope='Manager maintenance sweep after new query admissions; no scientific retries, numerical changes, fit jobs or completed observations.',registered_utc=now()))
    sweep()


if __name__=='__main__':{'qualify':qualify,'stage':stage,'sweep':sweep}[sys.argv[1]]()
