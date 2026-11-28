"""Supply the already registered inherited R7 query methods without refitting.

The original routines and their bytecode are retained. Only their registration
reader, or the context routine using that reader, receives a scoped dependency.
All other reads and all numerical arguments are unchanged.
"""
from .common import *
import copy
import importlib
import sys
import types

REG = ROOT / 'registrations/round07-source-portfolio-v1.json'
EVAL = ROOT / 'registrations/round07-portfolio-evaluation-v1.json'
ADMISSION = ROOT / 'registrations/round07-query-metadata-adapter-v2.json'
QUAL = ROOT / 'reports/round07-query-metadata-qualification-v2.json'
CORES = ['reference_queries', 'reference_geometry', 'reference_score_v2']


def overlay(value, inherited):
    assert 'query_methods' not in value
    result = copy.deepcopy(value)
    result['query_methods'] = copy.deepcopy(inherited['query_methods'])
    assert set(result) - set(value) == {'query_methods'}
    assert {k: v for k, v in result.items() if k != 'query_methods'} == value
    return result


def scoped_read(path):
    result = read(path)
    if Path(path) == REG:
        admission = read(ADMISSION)
        assert admission['original_registration'] == bind(REG)
        inherited = result['source_registration']
        assert inherited == admission['inherited_registration'] == bind(inherited['path'])
        result = overlay(result, read(inherited['path']))
        assert result['query_methods'] == admission['query_methods']
    return result


def injected(function, **dependencies):
    namespace = dict(function.__globals__)
    namespace.update(dependencies)
    result = types.FunctionType(function.__code__, namespace, function.__name__,
                                function.__defaults__, function.__closure__)
    result.__kwdefaults__ = function.__kwdefaults__
    assert result.__code__ is function.__code__
    return result


def routine(kind):
    queries = importlib.import_module(MODULE + '.reference_queries')
    adapted_context = injected(queries.context, read=scoped_read)
    if kind == 'place':
        return injected(queries.place, context=adapted_context)
    module = importlib.import_module(MODULE + '.' +
                                   {'geometry': 'reference_geometry', 'score': 'reference_score_v2'}[kind])
    return injected(module.run, **({'context': adapted_context} if kind == 'geometry' else {'read': scoped_read}))


def qualify():
    original = read(REG)
    inherited = read(original['source_registration']['path'])
    before = copy.deepcopy(original)
    updated = overlay(original, inherited)
    assert original == before
    assert updated['query_methods'] == ['micro_source10', 'queryfermi_source10', 'querygeometry_source15_r1']
    rejected = False
    try:
        overlay(updated, inherited)
    except AssertionError:
        rejected = True
    assert rejected
    assert scoped_read(EVAL) == read(EVAL)
    assert scoped_read(REG) == updated
    queries = importlib.import_module(MODULE + '.reference_queries')
    geometry = importlib.import_module(MODULE + '.reference_geometry')
    score = importlib.import_module(MODULE + '.reference_score_v2')
    for kind, original_function in [('place', queries.place), ('geometry', geometry.run), ('score', score.run)]:
        assert routine(kind).__code__ is original_function.__code__
    # Context exposes identical original file/array bindings, differing only in
    # the inherited metadata field. No query output is computed in qualification.
    import numpy as np
    witnesses = []
    for arm in read(EVAL)['eligible_arms']:
        name = original['names'][arm]
        a = queries.context(name)
        b = injected(queries.context, read=scoped_read)(name)
        for index in [0, 2, 3, 4]:
            assert a[index] == b[index]
        assert b[1] == updated
        for index in [5, 6]:
            np.testing.assert_array_equal(a[index], b[index])
        witnesses.append(name)
    immutable(QUAL, dict(status='passed', original_registration_unchanged=bind(REG),
        admission=bind(ADMISSION), sole_added_field='query_methods',
        inherited_methods_exact=True, existing_field_rejected=True,
        other_path_read_unchanged=True, all_three_numerical_function_code_objects_identical=True,
        original_contexts_and_numerical_arrays_identical=witnesses,
        source=bind(Path(__file__)), completed_utc=now()))


def run(kind, name, method):
    admission = read(ADMISSION)
    assert admission['status'] == 'admitted' and admission['source'] == bind(Path(__file__))
    qualification = read(QUAL)
    assert qualification['status'] == 'passed' and qualification['admission'] == bind(ADMISSION)
    for binding in admission['cores']:
        assert bind(binding['path']) == binding
    assert name in read(REG)['names'].values() and method in admission['query_methods']
    function = routine(kind)
    if kind == 'geometry':
        assert method == 'querygeometry_source15_r1'
        function(name)
    else:
        function(name, method)
    fit = ROOT / 'fits' / name / 'fit.json'
    output = (ROOT / 'scores' / name / method / read(fit)['panel'] / 'summary.json'
              if kind == 'score' else ROOT / 'placements' / name / method / 'dev_queries.00000000-4096.json')
    result = read(output)
    assert result['status'] == 'complete' and result['registration'] == bind(REG)
    immutable(proof_path(kind, name, method), dict(status='complete', result=bind(output),
        admission=bind(ADMISSION), qualification=bind(QUAL),
        original_registration=bind(REG), inherited_registration=admission['inherited_registration'],
        source=bind(Path(__file__)), numerical_core=admission['cores'][CORES.index(
            {'place': 'reference_queries', 'geometry': 'reference_geometry', 'score': 'reference_score_v2'}[kind])],
        metadata_only=True, completed_utc=now()))


def proof_path(kind, name, method):
    return ROOT / 'reports/portfolio-query-metadata-v2' / name / (kind + '-' + method + '.json')


def stage():
    from .stage_benchmarks import job
    from .scheduler_phase_v3 import validate
    original = read(REG)
    inherited = original['source_registration']
    assert bind(inherited['path']) == inherited
    immutable(ADMISSION, dict(status='admitted', original_registration=bind(REG),
        evaluation_registration=bind(EVAL), inherited_registration=inherited,
        query_methods=read(inherited['path'])['query_methods'],
        reason='R7 froze the three inherited query predictors in prose but omitted their machine-readable list. Four placement attempts stopped at this metadata lookup before numerical insertion.',
        interpretation='Metadata adapter only; original fits, preparations, registration, code, and failed attempts retained. Resources, priorities and numerical arguments unchanged. Score summary paths now explicit.',
        cores=[bind(Path(__file__).with_name(c + '.py')) for c in CORES],
        source=bind(Path(__file__)), admitted_utc=now()))
    qualify()
    rows = []
    for arm in read(EVAL)['eligible_arms']:
        name = original['names'][arm]
        for suffix, kind, method in [
            ('micro_source10', 'place', 'micro_source10'),
            ('queryfermi_source10', 'place', 'queryfermi_source10'),
            ('geometry', 'geometry', 'querygeometry_source15_r1'),
            *[('score-' + m, 'score', m) for m in read(inherited['path'])['query_methods']]]:
            old = 'r07-portfolio-' + arm + '-' + suffix
            new = old + '-metadata-v2'
            queue = read(ROOT / 'queue' / (old + '.json'))
            spec = read(queue['job']['path'])
            receipt = ROOT / 'jobs' / old / 'receipt.json'
            if kind == 'place':
                failed = read(receipt)
                assert failed['status'] == 'failed'
                assert "KeyError: 'query_methods'" in Path(failed['log']).read_text()
                assert not (ROOT / 'placements' / name / method).exists()
            else:
                assert not (ROOT / 'jobs' / old / 'state.json').exists()
            immutable(ROOT / 'queue-cancelled' / (old + '.json'), dict(
                reason='Use inherited query-method metadata through a qualified scoped adapter.',
                successor=new, admission=bind(ADMISSION), cancelled_utc=now()))
            output = (ROOT / 'scores' / name / method / read(ROOT / 'fits' / name / 'fit.json')['panel'] / 'summary.json'
                      if kind == 'score' else Path(spec['expected_outputs'][0]))
            assert not output.exists()
            job(new, [PYTHON, '-m', MODULE + '.portfolio_query_metadata_v2', 'run', kind, name, method],
                gpu=spec['gpu'], fit=spec['is_fit'], seconds=spec['seconds'],
                threads=spec['threads'], memory=spec['memory_gib'], disk=spec['disk_gib'],
                env=spec.get('env'), outputs=[output, proof_path(kind, name, method)],
                dependencies=[*queue['dependencies'], ADMISSION, QUAL], priority=queue['priority'])
            sp = ROOT / 'specs' / (new + '.job.json')
            validate(read(sp), read(ROOT / 'campaign.json'))
            successor = read(sp)
            for key in ['gpu', 'is_fit', 'seconds', 'threads', 'memory_gib', 'disk_gib']:
                assert successor[key] == spec[key]
            rows.append(dict(original=queue['job'], successor=bind(sp), output=str(output),
                             failed_attempt=bind(receipt) if receipt.exists() else None))
    immutable(ROOT / 'reports/round07-query-metadata-successors-v2.json', dict(
        status='staged', admission=bind(ADMISSION), qualification=bind(QUAL),
        jobs=rows, source=bind(Path(__file__)), staged_utc=now()))
    print('R7 query metadata qualified;12 resource-identical successors staged.', flush=True)


if __name__ == '__main__':
    {'stage': stage, 'run': run}[sys.argv[1]](*sys.argv[2:])
