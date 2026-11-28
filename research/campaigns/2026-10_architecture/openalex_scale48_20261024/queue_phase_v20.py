"""Unlock existing local-seed CPU searches with four short baseline scores."""
from .common import *
from . import queue_phase_v19 as previous
from .queue_phase_v11 import injected
from .queue_phase_v15 import reader
import sys

QUAL=ROOT/'reports/queue-phase-v20-qualification-v1.json'
POLICY=ROOT/'registrations/local-seed-score-tail-priority-v1.json'
IDS=[f'reference-seed-lines-{seed}-{arm}-score' for seed in [43,44] for arm in ['querylines8_s1','querylines8_s2']]


def adapted():
    loop=previous.adapted();rows=read(POLICY)['jobs']
    result=injected(loop,read=reader(loop.__globals__['read'],{v['queue_item']['path']:v for v in rows}))
    assert result.__code__ is loop.__code__
    return result


def qualify():
    q=read(previous.QUAL);assert q['status']=='passed' and q['source']==bind(previous.__file__)
    rows=[]
    inventory=read(ROOT/'reports/campaign-inventory-v3-latest.json')['inventory'];v=read(inventory['path'])
    assert v['benchmark_totals']['fit_review_passed']==v['benchmark_totals']['conditions']==26
    for identifier in IDS:
        path=ROOT/'queue'/(identifier+'.json');item=read(path);spec=read(item['job']['path']);folder=ROOT/'jobs'/identifier
        assert bind(item['job']['path'])==item['job'] and not (folder/'state.json').exists() and not (folder/'receipt.json').exists()
        assert spec['gpu'] and not spec['is_fit']
        expected=(300,4,16)
        assert (spec['seconds'],spec['threads'],spec['memory_gib'])==expected
        assert item['priority']==88 and all(Path(p).exists() for p in item['dependencies'])
        rows.append(dict(id=identifier,queue_item=bind(path),job=item['job'],original_priority=item['priority'],effective_priority=29))
    immutable(POLICY,dict(status='registered',jobs=rows,source=bind(__file__),canonical_fit_completion_inventory=inventory,
        purpose='Four existing baseline score jobs unlock the already registered four-start and selective-search CPU replications for completed local seeds43/44. Keep ready canonical scores ahead at priorities22/28; run these four at29 before subsequent truth75 so dependent CPU searches can overlap remaining benchmark work. No new experiment, fit, score definition or resource reservation is introduced.',
        original_queue_items_dependencies_specs_and_numerical_commands_preserved=True,no_running_job_preemption=True,
        resource_caps_fit_cutoff_and_deadline_unchanged=True,registered_utc=now()))
    original=previous.adapted().__globals__['read'];overlay=adapted().__globals__['read'];checks=0
    for path in (ROOT/'queue').glob('*.json'):
        before=original(path);after=overlay(path)
        assert after==(dict(before,priority=29) if before['id'] in IDS else before);checks+=1
    assert overlay(ROOT/'campaign.json')==original(ROOT/'campaign.json')
    immutable(QUAL,dict(status='passed',source=bind(__file__),previous=bind(previous.__file__),previous_qualification=bind(previous.QUAL),policy=bind(POLICY),
        all_queue_reads_checked=checks,overrides=len(rows),same_controller_code_object=True,unchanged_scheduler_module=True,
        all_other_priorities_and_resources_unchanged=True,completed_utc=now()))
    print('Queue v20 qualified',checks,'queue reads; four baseline-score priorities',flush=True)


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(__file__)
    for key in ['previous','previous_qualification','policy']:assert bind(q[key]['path'])==q[key]
    injected(previous.run,adapted=adapted)()


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]]()
