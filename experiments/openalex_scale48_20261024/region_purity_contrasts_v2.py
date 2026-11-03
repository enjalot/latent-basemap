"""Correct the metadata shape assertion: query × budget × vocabulary.

The paired estimator is axis-agnostic and unchanged. The original registration
and numerical functions remain bound; only one shape assertion is adapted.
"""
from .common import *
from . import region_purity_contrasts as original
from .stage_benchmarks import job
from .scheduler_phase_v3 import validate
import ast
import inspect
import numpy as np
import sys

ADMISSION = ROOT / 'registrations/region-purity-contrast-shape-v2.json'


def adapted():
    tree = ast.parse(inspect.getsource(original.run))
    changes = 0
    for node in ast.walk(tree):
        if isinstance(node, ast.Assert) and ast.unparse(node.test) == 'x.shape == y.shape == source.shape == (128, 2, 4)':
            node.test = ast.parse('x.shape == y.shape == source.shape == (128, len(a["budget_labels"]), len(a["vocabularies"]))', mode='eval').body
            changes += 1
    assert changes == 1
    namespace = dict(original.__dict__)
    exec(compile(ast.fix_missing_locations(tree), original.__file__, 'exec'), namespace)
    return namespace['run']


def stage():
    original_binding = bind(original.__file__)
    x = np.arange(64*4*2, dtype=float).reshape(64,4,2)/(64*4*2)
    paired = original.paired(x, x, np.ones_like(x), np.repeat(np.arange(32), 2))
    np.testing.assert_array_equal(paired['estimates'], np.zeros((3,4,2)))
    np.testing.assert_array_equal(paired['ci95'], np.zeros((2,3,4,2)))
    adapted()
    examples = []
    for path in sorted((ROOT/'reports/region-purity-maps').glob('*.json')):
        value = read(path)
        shape = np.load(value['per_query_map_agreement']['path'], mmap_mode='r').shape
        assert shape == (128, len(value['budget_labels']), len(value['vocabularies'])) == (128,4,2)
        examples.append(dict(report=bind(path), shape=list(shape)))
    assert examples
    immutable(ADMISSION, dict(status='admitted', original_core=original_binding,
        original_registration=bind(original.REG), changed_assertions=1,
        reason='Pre-execution inspection found the new contrast runner asserted query×vocabulary×budget, but the qualified map producer saves query×budget×vocabulary. Numerical estimators are unchanged.',
        source=bind(Path(__file__)), qualification=dict(status='passed', axis_schema_reports=examples,
            unchanged_estimator_zero_fixture=True, exact_single_assertion_replacement=True), admitted_utc=now()))
    rows = []
    for c in read(original.REG)['comparisons']:
        old = c['job']; new = old + '-shape-v2'
        q = read(ROOT/'queue'/(old+'.json')); spec = read(q['job']['path'])
        state = ROOT/'jobs'/old/'state.json'; receipt = ROOT/'jobs'/old/'receipt.json'
        if state.exists():
            assert receipt.exists() and read(receipt)['status'] == 'failed'
            assert 'source.shape == (128, 2, 4)' in Path(read(receipt)['log']).read_text()
        assert not Path(c['output']).exists()
        immutable(ROOT/'queue-cancelled'/(old+'.json'), dict(successor=new,
            admission=bind(ADMISSION), reason='Use the qualified original map axis schema.', cancelled_utc=now()))
        job(new, [PYTHON, '-m', MODULE+'.region_purity_contrasts_v2', 'run', c['index']],
            gpu=spec['gpu'], fit=spec['is_fit'], seconds=spec['seconds'], threads=spec['threads'],
            memory=spec['memory_gib'], disk=spec['disk_gib'], outputs=spec['expected_outputs'],
            dependencies=[*q['dependencies'], ADMISSION], priority=q['priority'], env=spec.get('env'))
        sp=ROOT/'specs'/(new+'.job.json');validate(read(sp),read(ROOT/'campaign.json'))
        rows.append(dict(original=q['job'], successor=bind(sp)))
    immutable(ROOT/'reports/region-purity-contrast-shape-successors-v2.json',
        dict(status='staged', jobs=rows, admission=bind(ADMISSION), staged_utc=now()))
    print('Region contrast metadata shape corrected in',len(rows),'successors.',flush=True)


def run(index):
    a = read(ADMISSION)
    assert a['source'] == bind(Path(__file__)) and a['original_core'] == bind(original.__file__)
    adapted()(index)


if __name__ == '__main__':
    {'stage': stage, 'run': run}[sys.argv[1]](*sys.argv[2:])
