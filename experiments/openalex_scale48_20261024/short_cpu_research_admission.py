"""Shorter initial CPU time limits without changing any scientific work."""
from .common import *
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate as validate_job
import copy
import sys

QUAL=ROOT/'reports/short-cpu-research-qualification-v1.json'
REG=ROOT/'registrations/short-cpu-research-admission-v1.json'
IDS=['r30-support2m-ref1m-place','r31-support2m-ref1m-score']


def revised(identifier):
    item=read(ROOT/'queue'/(identifier+'.json'));assert item['job']==bind(item['job']['path'])
    original=read(item['job']['path']);assert original['seconds']==1200 and not original['gpu'] and not original['is_fit']
    successor=copy.deepcopy(original);successor.update(id=identifier+'-600s-v2',seconds=600)
    assert {k:v for k,v in successor.items() if k not in ['id','seconds']}=={k:v for k,v in original.items() if k not in ['id','seconds']}
    validate_job(successor,read(ROOT/'campaign.json'))
    return item,original,successor


def qualify():
    cases=[];timings=[]
    for identifier in IDS:
        item,old,new=revised(identifier)
        assert not (ROOT/'jobs'/identifier/'state.json').exists() and not (ROOT/'jobs'/identifier/'receipt.json').exists()
        assert not (ROOT/'queue-cancelled'/(identifier+'.json')).exists()
        assert all(not Path(p).exists() for p in old['expected_outputs'])
        numerical=REPO/(old['argv'][2].replace('.','/')+'.py')
        cases.append(dict(original=item['job'],numerical_source=bind(numerical),successor=new,
            dependencies=item['dependencies'],priority=item['priority']))
    for identifier in ['r08-query-adaptive-zoom-1m-adapter-v2','r19-ladder-ref8m-multi',
            'round19-query-multistart-4m-place-bounds-v2','r19-window-support2m-flow-place']:
        p=ROOT/'jobs'/identifier/'receipt.json';r=read(p);assert r['status']=='complete'
        timings.append(dict(receipt=bind(p),wall_seconds=r['wall_seconds'],charged_cpu_seconds=r['charged_cpu_seconds']))
    assert max(r['wall_seconds'] for r in timings)<132
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),cases=cases,comparable_completed_timings=timings,
        same_numerical_argv_environment_outputs_dependencies_priority_memory_threads_and_disk=True,
        only_maximum_wall_seconds_reduced_1200_to_600=True,initial_jobs_unstarted_and_without_outputs=True,
        global_resource_and_deadline_caps_unchanged=True,
        rationale='The existing queue permits at most600-second CPU backfill behind a pending fit reservation. Related multistart/window runs are much shorter. The shorter cap is an admission choice, not a guarantee or new runtime forecast; a timeout remains a retained failed attempt.',
        no_new_scientific_outcome_opened=True,completed_utc=now()))
    print('Two initial CPU jobs qualified for shorter600-second reservations; numerical commands unchanged.',flush=True)


def admit():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for identifier,c in zip(IDS,q['cases']):
        assert bind(c['original']['path'])==c['original'] and bind(c['numerical_source']['path'])==c['numerical_source']
        assert not (ROOT/'jobs'/identifier/'state.json').exists() and not (ROOT/'jobs'/identifier/'receipt.json').exists()
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        correction='Reduce only two initial CPU maximum runtimes to600seconds so existing bounded backfill can execute unchanged work.',registered_utc=now()))
    for identifier,c in zip(IDS,q['cases']):
        item,old,new=revised(identifier);assert new==c['successor']
        immutable(ROOT/'queue-cancelled'/(identifier+'.json'),dict(successor=new['id'],admission=bind(REG),
            reason='Shorten conservative CPU reservation to the existing600-second backfill limit; preserve original specification.',cancelled_utc=now()))
        job(new['id'],new['argv'],seconds=new['seconds'],threads=new['threads'],memory=new['memory_gib'],disk=new['disk_gib'],
            gpu=new['gpu'],fit=new['is_fit'],outputs=new['expected_outputs'],dependencies=[*item['dependencies'],REG,QUAL],
            priority=item['priority'],env=new['env'])
    print('Two CPU backfill successors admitted; original registrations and numerical work preserved.',flush=True)


if __name__=='__main__':globals()[sys.argv[1]](*sys.argv[2:])
