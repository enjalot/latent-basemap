"""Serialize shared proposal registration without changing transfer numerics."""
from .common import *
from . import window_support_transfer as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import fcntl
import sys

REG = ROOT/'registrations/window-actual-support-execution-v2.json'


def routed_job(identifier, argv, **kwargs):
    argv = list(map(str, argv))
    if len(argv) > 2 and argv[2] == MODULE+'.window_support_transfer':
        argv[2] = MODULE+'.window_support_execution_v2'
    kwargs['dependencies'] = list(dict.fromkeys([*map(str, kwargs.get('dependencies', [])), str(REG)]))
    return job(identifier, argv, **kwargs)


def run(action, *args):
    if action == 'stage':
        q = read(original.QUAL)
        assert q['status'] == 'passed' and q['source'] == bind(original.__file__)
        assert not original.REG.exists()
        immutable(REG, dict(status='admitted', source=bind(Path(__file__)),
            original=bind(original.__file__), original_qualification=bind(original.QUAL),
            policy='All original command functions retain their code objects. Replace only the job-dispatch module and add this provenance dependency. Serialize prepare within each support size using flock so two eligible modes cannot race while registering shared family artifacts.',
            preparation_lock_scope='Registration and enqueue only; proposal fits run under the unchanged campaign scheduler.',
            registered_utc=now()))
    r = read(REG)
    assert r['source'] == bind(Path(__file__)) and r['original'] == bind(original.__file__)
    assert r['original_qualification'] == bind(original.QUAL)
    function = injected(getattr(original, action), job=routed_job)
    assert function.__code__ is getattr(original, action).__code__
    if action == 'prepare':
        support = int(args[1]); assert support in [2,4]
        original.BASE.mkdir(parents=True, exist_ok=True)
        with (original.BASE/f'.prepare-support{support}m.lock').open('a') as lock:
            fcntl.flock(lock, fcntl.LOCK_EX)
            return function(*args)
    return function(*args)


if __name__ == '__main__': run(*sys.argv[1:])
