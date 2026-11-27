"""Unchanged phase-v3 queue with an additive,DINO-only qualified phase policy."""
from .common import *
from . import queue_phase_v3 as queue
from .memory_phases import transition
from .dino_phase_extension import POLICY
import sys


def transition_policies(running):
    transition(running)
    if POLICY.exists():
        transition(running,policy_path=POLICY)


def qualify():
    from unittest.mock import patch
    with patch(__name__+'.transition') as called,patch.object(Path,'exists',return_value=False):
        states=[dict(id='original')];transition_policies(states)
        called.assert_called_once_with(states)
    with patch(__name__+'.transition') as called,patch.object(Path,'exists',return_value=True):
        states=[dict(id='original'),dict(id='dino')];transition_policies(states)
        assert called.call_count==2
        assert called.call_args_list[0].args==(states,)
        assert called.call_args_list[1].args==(states,) and called.call_args_list[1].kwargs==dict(policy_path=POLICY)
    write(ROOT/'reports/queue-phase-v4-qualification-v1.json',dict(status='passed',
        original_policy_always_called=True,extension_only_after_policy_exists=True,
        same_running_process_records_to_both_guards=True,queue_implementation_unchanged=bind(Path(queue.__file__)),
        enforcing_scheduler=bind(Path(__file__).with_name('scheduler_phase_v3.py')),
        guarded_phase_core=bind(Path(__file__).with_name('memory_phases.py')),source=bind(Path(__file__)),completed_utc=now()))


def run():
    qual=read(ROOT/'reports/queue-phase-v4-qualification-v1.json')
    assert qual['status']=='passed' and qual['source']==bind(Path(__file__))
    assert qual['queue_implementation_unchanged']==bind(Path(queue.__file__))
    queue.transition=transition_policies
    queue.run()


if __name__=='__main__':
    {'qualify':qualify,'run':run}[sys.argv[1]]()
