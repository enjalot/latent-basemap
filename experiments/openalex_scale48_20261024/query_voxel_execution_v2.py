"""Bind R26's matched-case roster from its owning R25 evaluation module."""
from .common import *
from . import query_voxel_search as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
from types import SimpleNamespace
from contextlib import redirect_stdout
import io
import sys

REG = ROOT/'registrations/round26-query-voxel-execution-v2.json'
QUAL = ROOT/'reports/query-voxel-execution-qualification-v2.json'


def reference_namespace():
    return SimpleNamespace(**dict(vars(original.reference),CASES=original.voxel.CASES))


def routed_job(identifier,argv,**kwargs):
    argv = list(map(str,argv))
    if len(argv)>2 and argv[2] == MODULE+'.query_voxel_search':
        argv[2] = MODULE+'.query_voxel_execution_v2'
    kwargs['dependencies'] = list(dict.fromkeys([*map(str,kwargs.get('dependencies',[])),str(REG),str(QUAL)]))
    return job(identifier,argv,**kwargs)


def admit():
    assert not original.MASTER.exists()
    assert not list((ROOT/'queue').glob('r26-*'))
    q = read(original.QUAL); assert q['status'] == 'passed' and q['source'] == bind(original.__file__)
    assert not hasattr(original.reference,'CASES')
    r = read(original.reference.MASTER)
    expected = [(c['source_support_rows']//1000000,c['reference_count']) for c in [r['initial_case'],*r['conditional_cases']]]
    assert original.voxel.CASES == expected
    captured = []; jobs = []
    smoke = injected(original.stage,reference=reference_namespace(),validate=lambda:None,
        immutable=lambda path,value:captured.append((path,value)),job=lambda *args,**kwargs:jobs.append((args,kwargs)))
    assert smoke.__code__ is original.stage.__code__
    with redirect_stdout(io.StringIO()): smoke()
    assert len(captured) == 1 and captured[0][0] == original.MASTER and len(jobs) == 2
    assert captured[0][1]['initial_case'] == list(expected[0])
    assert captured[0][1]['conditional_cases'] == expected[1:]
    failed = ROOT/'reports/query-voxel-registration-failed-v1.json'
    immutable(failed,dict(status='failed',action='R26 registration before any queued job',
        error="AttributeError: reference_voxel_refit has no attribute CASES; the roster is declared by reference_voxel_evaluation.",
        registration_created=False,query_jobs_created=False,numerical_experiment_attempted=False,
        source=bind(original.__file__),observed_utc=now()))
    immutable(QUAL,dict(status='passed',source=bind(Path(__file__)),original=bind(original.__file__),
        original_qualification=bind(original.QUAL),roster_source=bind(original.voxel.__file__),
        cases=expected,all_cases_match_original_reference_registration=True,
        dry_registration_without_writes_or_enqueues=True,dry_registered_jobs=len(jobs),
        original_command_code_objects_preserved=True,numerical_functions_unchanged=True,completed_utc=now()))
    immutable(REG,dict(status='admitted',source=bind(Path(__file__)),qualification=bind(QUAL),
        original=bind(original.__file__),failed_registration_attempt=bind(failed),
        correction='Supply the four matched cases from reference_voxel_evaluation through a local reference-module namespace. Preserve original command code objects and route their later commands through this wrapper. No numerical algorithm, selection rule or resource limit changes.',
        registered_utc=now()))


def run(action,*args):
    if action == 'stage': admit()
    r = read(REG); q = read(QUAL)
    assert r['source'] == q['source'] == bind(Path(__file__)) and r['qualification'] == bind(QUAL)
    assert r['original'] == q['original'] == bind(original.__file__)
    assert q['original_qualification'] == bind(original.QUAL) and q['roster_source'] == bind(original.voxel.__file__)
    assert [tuple(v) for v in q['cases']] == original.voxel.CASES
    function = injected(getattr(original,action),reference=reference_namespace(),job=routed_job)
    assert function.__code__ is getattr(original,action).__code__
    return function(*args)


if __name__ == '__main__': run(*sys.argv[1:])
