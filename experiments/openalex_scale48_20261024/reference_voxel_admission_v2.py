"""Use the already qualified heldout-prefix density source in R25 admissions."""
from .common import *
from . import reference_voxel_evaluation as original
from .queue_phase_v11 import injected
from .stage_benchmarks import job
import ast
import inspect
import sys


REG = ROOT/'registrations/round25-reference-voxel-query-admission-v2.json'
QUAL = ROOT/'reports/reference-voxel-query-admission-qualification-v2.json'


def adapted_stage_map():
    tree = ast.parse(inspect.getsource(original.stage_map)); changed = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Constant) and node.value == 'ref_heldout':
            node.value = 'ref_heldout-prefix1000000'; changed += 1
    assert changed == 1
    namespace = dict(original.__dict__, job=annotated_job)
    exec(compile(ast.fix_missing_locations(tree), original.__file__, 'exec'), namespace)
    return namespace['stage_map'], changed


def annotated_job(identifier, argv, **kwargs):
    argv = [str(x) for x in argv]
    if MODULE+'.reference_voxel_evaluation' in argv and argv[3] in ['admit', 'transfer_admit']:
        argv[2] = MODULE+'.reference_voxel_admission_v2'
    kwargs['dependencies'] = list(dict.fromkeys([*map(str, kwargs.get('dependencies', [])), str(REG), str(QUAL)]))
    return job(identifier, argv, **kwargs)


def validate():
    original.validate(); q = read(QUAL); r = read(REG)
    assert q['status'] == 'passed' and q['source'] == r['source'] == bind(Path(__file__))
    assert q['original'] == bind(original.__file__) and r['qualification'] == bind(QUAL)
    assert r['original_evaluation'] == bind(original.REG)
    for b in q['density_source_bindings']: assert bind(b['path']) == b


def admit(support, count):
    validate(); function = injected(original.admit, stage_map=adapted_stage_map()[0])
    assert function.__code__ is original.admit.__code__
    function(support, count)


def stage_admission(support, count):
    validate(); function = injected(original.stage_admission, job=annotated_job)
    assert function.__code__ is original.stage_admission.__code__
    function(support, count)


def transfer_admit():
    validate(); function = injected(original.transfer_admit, stage_admission=stage_admission)
    assert function.__code__ is original.transfer_admit.__code__
    function()


def stage():
    original.validate(); _, changed = adapted_stage_map(); bindings = []
    for count, population, role in [(1000000, 'ref_heldout-prefix1000000', 'ref_heldout'),
                                     (4000000, 'proj_8m-prefix4000000', 'proj_8m')]:
        p = ROOT/'data/density/openalex-denseon'/population/'complete.json'; d = read(p)
        assert d['status'] == 'complete' and d['reference_count'] == count and d['role'] == role
        bindings.append(bind(p))
    baseline = original.case(2, 1000000, 'baseline')
    assert read(original.density_path(baseline))['source_radii'] == bindings[0]
    for support, count in original.CASES:
        for arm in original.experiment.ARMS:
            assert not original.score_path(original.case(support, count, arm), original.PRIMARY).exists()
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), original=bind(original.__file__),
        path_literal_replacements=changed, density_source_bindings=bindings,
        original_native2d_control_density_source_replayed=True,
        admission_and_transfer_code_objects_preserved=True,
        all_query_fit_score_gate_and_density_numerical_functions_unchanged=True,
        research_query_outcomes_not_yet_available=True, completed_utc=now()))
    identifiers = ['r25-support2m-reference1m-direct512-voxel-reference-query-admit',
                   'r25-reference-voxel-transfer-admit']
    plans = []
    for identifier in identifiers:
        qp = ROOT/'queue'/(identifier+'.json'); queue = read(qp); spec = read(queue['job']['path'])
        assert not (ROOT/'jobs'/identifier/'state.json').exists()
        assert spec['argv'][2] == MODULE+'.reference_voxel_evaluation' and spec['argv'][3] in ['admit', 'transfer_admit']
        plans.append(dict(original_queue=bind(qp), original_spec=queue['job'], successor=identifier+'-density-prefix-v2'))
    immutable(REG, dict(status='admitted', source=bind(Path(__file__)), qualification=bind(QUAL),
        original_evaluation=bind(original.REG), successors=plans,
        correction='The existing heldout 1M density source is ref_heldout-prefix1000000. Replace only that stage-map path literal and route the initial and conditional future admissions through this qualified wrapper. The population, source radii, numerical producers and gates are unchanged.',
        no_query_evaluation_attempt_failed=True, registered_utc=now()))
    for plan in plans:
        queue = read(plan['original_queue']['path']); spec = read(plan['original_spec']['path'])
        immutable(ROOT/'queue-cancelled'/(queue['id']+'.json'), dict(successor=plan['successor'],
            reason='Bind the existing qualified heldout density-prefix path before any R25 query admission.',
            registration=bind(REG), cancelled_utc=now()))
        annotated_job(plan['successor'], spec['argv'], gpu=spec['gpu'], fit=spec['is_fit'],
            seconds=spec['seconds'], threads=spec['threads'], memory=spec['memory_gib'], disk=spec['disk_gib'],
            outputs=spec['expected_outputs'], dependencies=queue['dependencies'], priority=queue['priority'])
    print('R25 density-prefix admission repaired before query evaluation; two unstarted admissions retained as cancelled.', flush=True)


if __name__ == '__main__': {'stage': stage, 'admit': admit, 'transfer_admit': transfer_admit}[sys.argv[1]](*sys.argv[2:])
