"""Actual4M-support transfer of the qualified voxel reference-count ladder."""
from .common import *
from . import voxel_projection_scaling as original
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import ast
import contextlib
import io
import sys

QUAL = ROOT/'reports/voxel4m-projection-adapter-qualification-v1.json'
ADMIT = ROOT/'registrations/voxel4m-projection-admission-v1.json'
REG = ROOT/'registrations/voxel4m-projection-scaling-v1.json'
FORECAST = ROOT/'reports/voxel4m-projection-forecast-v1.json'
CHECK = ROOT/'reports/voxel4m-projection-forecast-check-v1.json'
REPORT = ROOT/'reports/voxel4m-projection-scaling-v1.json'
EXTRA = ROOT/'registrations/voxel4m-projection-support-comparisons-v1.json'
NAMES = [name.replace('support2m-', 'support4m-') for name in original.NAMES]


def adapted():
    tree = ast.parse(Path(original.__file__).read_text())
    functions = [node for node in tree.body if isinstance(node, ast.FunctionDef)]
    assert [f.name for f in functions] == ['compare', 'stage', 'forecast', 'check', 'readout']
    before = ast.dump(ast.Module(body=functions, type_ignores=[]))
    changes = []; reversed_nodes = []
    for function in functions:
        for node in ast.walk(function):
            if not isinstance(node, ast.Constant): continue
            old = node.value; new = old
            if type(old) is int and old == 2000000:
                new = 4000000
            elif isinstance(old, str):
                new = old.replace('voxel2m', 'voxel4m').replace('VOXEL2M', 'VOXEL4M')
                new = new.replace('.voxel_projection_scaling', '.voxel_projection_scaling_4m')
                new = new.replace('Both 2M512 voxel BCE', 'Both 4M512 voxel BCE')
                new = new.replace('4M voxel support remains a separate pending matched experiment.',
                    'The registered2M and4M support teachers stay separate; references are inserted without refitting.')
            if new != old:
                changes.append(dict(function=function.name, before=old, after=new))
                reversed_nodes.append((node, old)); node.value = new
    assert sum(type(c['before']) is int for c in changes) == 2
    namespace = dict(original.__dict__, __file__=__file__, REG=REG, FORECAST=FORECAST,
        CHECK=CHECK, REPORT=REPORT, NAMES=NAMES)
    module = ast.Module(body=functions, type_ignores=[])
    ast.fix_missing_locations(module); exec(compile(module, __file__, 'exec'), namespace)
    for node, old in reversed_nodes: node.value = old
    assert ast.dump(module) == before
    return namespace, changes


def qualify():
    namespace, changes = adapted()
    for name in ['models', 'draws', 'series', 'score', 'load', 'array', 'bootstrap', 'diagnostics']:
        assert namespace[name] is getattr(original, name)
    assert namespace['COUNTS'] is original.COUNTS and namespace['METHOD'] == original.METHOD
    assert original.COUNTS == [1000000, 2000000, 4000000, 8000000]
    # Inspect teacher metadata only. No projection outcomes or frontier values.
    teachers = []
    for name in NAMES:
        p = ROOT/'fits'/name/'fit.json'; f = read(p)
        assert f['status'] == 'complete' and f['training_rows'] == 4000000 and f['dimension'] == 3
        assert not f['query_interactions']
        teachers.append(bind(p))
        assert not any(original.score(name, n).exists() for n in original.COUNTS)
    # The original source has an explicit forecast dependency on every8M score.
    stage_source = ast.unparse(next(n for n in ast.parse(Path(original.__file__).read_text()).body
        if isinstance(n, ast.FunctionDef) and n.name == 'stage'))
    assert '[FORECAST] if n == 8000000 else []' in stage_source
    immutable(QUAL, dict(status='passed', source=bind(Path(__file__)), original=bind(original.__file__),
        literal_changes=changes, reversed_AST_exact=True, numerical_function_objects_unchanged=True,
        reference_counts_unchanged=original.COUNTS, prospective8m_dependency_preserved=True,
        teachers=teachers, new_reference_scale_scores_read=False,
        inherited_registration=bind(original.REG), completed_utc=now()))
    print('4M voxel ladder adapter qualified', len(changes), 'literal changes', flush=True)


def checked():
    q = read(QUAL)
    assert q['status'] == 'passed' and q['source'] == bind(Path(__file__))
    assert q['original'] == bind(original.__file__)
    namespace, changes = adapted(); assert changes == q['literal_changes']
    return namespace


def admit():
    checked(); deps = []
    for name in NAMES:
        for method in ['mean1', 'micro_source10', original.METHOD]:
            deps += [ROOT/'scale-scores'/name/method/'heldout-1000000/summary.json',
                     ROOT/'reports/scale-source-excess'/name/method/'heldout-1000000.json']
    immutable(ADMIT, dict(status='admitted_pending_heldout_frontier', source=bind(Path(__file__)),
        qualification=bind(QUAL), original_ladder=bind(original.REG), names=NAMES,
        selection='Same registered heldout frontier: nondominated B15/B250/B2000 and negative mean source-distance excess. The unchanged selector must confirm both cold and occupancy BCE arms and no alternate query method before this paired ladder proceeds.',
        evaluation='Both accepted4M teachers,all1M/2M/4M/8M projection prefixes,all six budgets,density,source-distance excess,tile loading/coverage and broad diagnostics. Freeze forecasts before8M scores. Retain matched2D dimension contrasts and add3D support4M minus2M at every prefix.',
        counts=original.COUNTS, resources='Two bounded GPU insertions at2400seconds/14GiB plus exact scores anddiagnostics; existing campaign andGPU budgets apply. This transfers an existing eligible method, not a new scientific round.',
        protected_roles_opened=False, registered_utc=now()))
    identifier = 'voxel4m-projection-ladder-admission'
    job(identifier, [PYTHON, '-m', MODULE+'.voxel_projection_scaling_4m', 'stage'], seconds=300,
        threads=2, memory=4, disk=.03, outputs=[REG, EXTRA],
        dependencies=[ADMIT, QUAL, original.REG, *deps], priority=35)
    validate(read(ROOT/'specs'/(identifier+'.job.json')), read(ROOT/'campaign.json'))
    print('4M voxel ladder waits for all six heldout frontier cells', flush=True)


def stage():
    namespace = checked(); captured = []
    def capture(identifier, argv, **kwargs):
        if identifier == 'voxel4m-projection-readout':
            captured.append((identifier, argv, kwargs))
        else:
            job(identifier, argv, **kwargs)
    namespace['job'] = capture
    namespace['stage']()
    assert len(captured) == 1
    contrasts = []
    for name, smaller in zip(NAMES, original.NAMES):
        for count in original.COUNTS:
            control = original.score(smaller, count); candidate = original.score(name, count)
            output = namespace['compare'](f'{count}-{name}-support', control, {'support4m': candidate})
            contrasts.append(dict(name=name, control_name=smaller, reference_count=count, output=str(output)))
    immutable(EXTRA, dict(status='registered', registration=bind(REG), admission=bind(ADMIT),
        comparisons=contrasts, qualification=bind(QUAL), source=bind(Path(__file__)),
        interpretation='Matched reference populations and512owners, fixed3D method; support changes2M to4M. Two support sizes provide a doubling contrast, not a support scaling law.', registered_utc=now()))
    identifier, argv, kwargs = captured[0]
    kwargs['dependencies'] = [*kwargs['dependencies'], EXTRA, *[r['output'] for r in contrasts]]
    job(identifier, argv, **kwargs)
    print('4M voxel ladder adds eight matched source-support contrasts', flush=True)


def forecast(): checked()['forecast']()
def check(): checked()['check']()
def readout(): checked()['readout']()


if __name__ == '__main__':
    {'qualify': qualify, 'admit': admit, 'stage': stage, 'forecast': forecast,
     'check': check, 'readout': readout}[sys.argv[1]]()
