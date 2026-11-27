"""Bring the fitted R16 mechanism cells' bounded projections ahead of bulk work."""
from .common import *
from . import queue_phase_v13 as previous
from .queue_phase_v11 import injected
import sys


QUAL=ROOT/'reports/queue-phase-v14-qualification-v1.json'
POLICY=ROOT/'registrations/round16-projection-priority-v1.json'


def reader(overrides):
    def effective(path):
        value=read(path)
        key=str(Path(path))
        if key in overrides:
            item=overrides[key]
            assert bind(path)==item['queue_item']
            assert value['job']==item['job'] and value['priority']==item['original_priority']
            return dict(value,priority=item['effective_priority'])
        return value
    return effective


def adapted():
    policy=read(POLICY);overrides={row['queue_item']['path']:row for row in policy['jobs']}
    loop=previous.adapted();result=injected(loop,read=reader(overrides))
    assert loop.__code__ is result.__code__
    return result


def qualify():
    q=read(previous.QUAL);assert q['status']=='passed' and q['source']==bind(previous.__file__)
    assert not list((ROOT/'reports/negative-window-refinement').glob('*/*/summary.json'))
    records=[]
    for path in sorted((ROOT/'queue').glob('projection-piece-r16-*.json')):
        item=read(path);spec=read(item['job']['path']);argv=spec['argv']
        assert bind(item['job']['path'])==item['job']
        assert argv[2:4]==[MODULE+'.negative_window_evaluation','place']
        assert not spec['gpu'] and not spec['is_fit'] and spec['seconds']==600 and spec['threads']==4 and spec['memory_gib']==4
        assert item['priority']==74 and not (ROOT/'jobs'/item['id']/'state.json').exists()
        arm=argv[5];priority=72 if arm in ['absolute_auto','global_auto'] else 73
        records.append(dict(queue_item=bind(path),job=item['job'],original_priority=74,effective_priority=priority,
            support_rows=int(argv[4]),arm=arm,role=argv[6],first=int(argv[7])))
    assert len(records)==108 and sum(row['effective_priority']==72 for row in records)==54
    immutable(POLICY,dict(status='registered',jobs=records,source=bind(Path(__file__)),
        purpose='Obtain mechanism results before most of the campaign is spent on long bulk canonical insertion. Absolute-window versus global-window controls at allthree scales precede the other six prior/fraction cells; all12 cells still run.',
        no_R16_query_outcomes_available=True,original_queue_items_preserved=True,
        numerical_specs_dependencies_and_resource_limits_unchanged=True,
        no_running_jobs_preempted=True,registered_utc=now()))
    overlay=reader({row['queue_item']['path']:row for row in records})
    for row in records:
        before=read(row['queue_item']['path']);after=overlay(row['queue_item']['path'])
        assert after==dict(before,priority=row['effective_priority'])
    assert overlay(ROOT/'campaign.json')==read(ROOT/'campaign.json')
    adapted()
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),previous=bind(previous.__file__),
        previous_qualification=bind(previous.QUAL),policy=bind(POLICY),all108_queue_overrides_checked=True,
        identical_controller_code_object=True,no_numeric_spec_or_input_changes=True,
        ordinary_reads_unchanged=True,resource_and_GPU_drain_policy_inherited=True,completed_utc=now()))
    print('R16 bounded-projection priority overlay qualified for108 unstarted jobs')


def run():
    q=read(QUAL);assert q['status']=='passed' and q['source']==bind(Path(__file__))
    for key in ['previous','previous_qualification','policy']:assert bind(q[key]['path'])==q[key]
    injected(previous.run,adapted=adapted)()


if __name__=='__main__':{'qualify':qualify,'run':run}[sys.argv[1]]()
